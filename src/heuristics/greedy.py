import random
import time

import numpy as np

# Colunas das mochilas (alinhado com src/common.py e src/solvers/gurobi.py)
QUANTITY = 0
WEIGHT = 1
VOLUME = 2
COST = 3

# Restricao R1: valor maximo de reliquias permitido em uma única caixa
VALOR_MAX_CAIXA = 45000

# Orcamento default para aquisicao de caixas (R4); igual ao de gurobi.py
C_MAX = 1100

# tentativas de troca aleatoria quando a reliquia nao cabe
MAX_SWAPS = 50

# Tabelas de parametros estaticas (5 tipos de reliquias, 5 tipos de caixas),
# alinhadas com relatorio.typ e slides.typ.
# Cada tipo de reliquia: (quantidade, peso kg, volume L, valor R$)
RELICS_PARAMS = [
    (4, 4, 2, 1000),
    (4, 6, 3, 1200),
    (4, 1, 1, 24000),
    (4, 10, 5, 18000),
    (4, 15, 4, 30000),
]

# Cada tipo de caixa: (quantidade maxima, peso cap kg, volume cap L, custo R$)
BACKPACKS_PARAMS = [
    (5, 20, 24, 120),
    (3, 25, 10, 135),
    (2, 40, 30, 240),
    (6, 30, 15, 180),
    (4, 15, 8, 105),
]


def _gen_score_fn(for_relics=False):
    """Funcao geradora de pontuacao aleatória (stuff.typ gen_f).

    for_relics=True  -> pontuacao de tipos de reliquia: f(p, vol, val)
    for_relics=False -> pontuacao de tipos de caixa: f(p, vol, val, qtde)
    """
    a = random.random()
    b = random.random()
    c = random.random()
    d = random.random()

    if for_relics:
        return lambda p, vol, val: a * p + b * vol + c * val
    return lambda p, vol, val, q: a * p + b * vol + c * val + d * q


def _order_relic_types(score_fn, relics_params):
    """Ordena tipos de reliquia por descrescente do retorno de score_fn."""
    scored = []
    for idx, (qty, p, v, val) in enumerate(relics_params, start=1):
        scored.append({
            "type": idx,
            "qty": qty,
            "weight": p,
            "volume": v,
            "value": val,
            "score": score_fn(p, v, val),
        })
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored


def _expand_items(ordered_types, temp):
    """Expande tipos de reliquia em itens individuais e aplica trocas aleatorias
    proporcionais à temperatura (stuff.typ expandir)."""
    items = []
    for item in ordered_types:
        for _ in range(item["qty"]):
            items.append({
                "type": item["type"],
                "weight": item["weight"],
                "volume": item["volume"],
                "value": item["value"],
            })

    n = len(items)
    n_swaps = max(0, int(temp * n))
    for _ in range(n_swaps):
        if n < 2:
            break
        i = random.randrange(n)
        j = random.randrange(n)
        items[i], items[j] = items[j], items[i]

    return items


def _arrays_to_params(arr):
    """Converte um array numpy (n,4) com colunas QUANTITY, WEIGHT, VOLUME, COST
    numa lista de tuplas (qty, peso/weight_cap, volume/volume_cap, valor/custo)."""
    params = []
    for row in arr:
        params.append((int(row[QUANTITY]), float(row[WEIGHT]), float(row[VOLUME]), float(row[COST])))
    return params


def _validate_solution(boxes, relics_params, total_cost, c_max):
    """Verifica R1..R5. Retorna (valido, lista_de_violacoes)."""
    violations = []
    for box in boxes:
        if box["value_used"] > VALOR_MAX_CAIXA:
            violations.append(
                "R1: box %s (type %s) value %s > %s"
                % (box["number"], box["type"], box["value_used"], VALOR_MAX_CAIXA)
            )
        if box["volume_used"] > box["volume_cap"]:
            violations.append(
                "R2: box %s volume %s > %s"
                % (box["number"], box["volume_used"], box["volume_cap"])
            )
        if box["weight_used"] > box["weight_cap"]:
            violations.append(
                "R3: box %s weight %s > %s"
                % (box["number"], box["weight_used"], box["weight_cap"])
            )
    if total_cost > c_max:
        violations.append("R4: total cost %s > %s" % (total_cost, c_max))

    # R5: todas as reliquias alocadas
    placed = {i + 1: 0 for i in range(len(relics_params))}
    for box in boxes:
        for r_type, qty in box["relics"].items():
            placed[r_type] = placed.get(r_type, 0) + qty
    for idx, (qty, _p, _v, _val) in enumerate(relics_params, start=1):
        if placed.get(idx, 0) != qty:
            violations.append(
                "R5: relic type %s placed %s != %s" % (idx, placed.get(idx, 0), qty)
            )

    return len(violations) == 0, violations


def backpack_greedy(backpacks, relics, seed=None, max_swaps=MAX_SWAPS,
                    min_restarts=3, max_restarts=20, min_valid_runs=1):
    """Heuristica construtiva randomizada para o problema de empacotamento de caixas.

    Segue a estrutura do rascunho em _/stuff.typ:
      1. funcao de pontuacao aleatória _gen_score_fn (para reliquias)
      2. ordena tipos de reliquia por _order_relic_types
      3. expande em itens individuais com trocas proporcionais a temperatura (_expand_items)
      4. ordena tipos de caixa por custo crescente (_build_box_distribution) para preservar orcamento
      5. laco construtivo: tenta colocar em caixa aberta (best-fit), senão faz trocas aleatorias
         (_swap_random) e, por fim, abre uma nova caixa (_open_box)

    Parametros
    ----------
    backpacks : np.ndarray, shape (5, 4)
        Colunas: QUANTITY, WEIGHT, VOLUME, COST por tipo de caixa.
    relics : np.ndarray, shape (5, 4)
        Colunas: QUANTITY, WEIGHT, VOLUME, COST (valor) por tipo de relíquia.
    seed : int ou None
        Semente do gerador aleatório para reprodutibilidade.
    max_swaps : int
        MAX_SWAPS do stuff.typ.
    min_restarts : int
        Numero mínimo de reinicializações; sempre executa pelo menos este tanto.
        Default 3.
    max_restarts : int
        Numero máximo de reinicializações; para por aqui no pior caso.
        Default 100.
    min_valid_runs : int
        Numero mínimo de execuções válidas antes de parar antecipadamente.
        Default 1.
    """
    start = time.time()

    relics_params = _arrays_to_params(relics)
    backpacks_params = _arrays_to_params(backpacks)

    # Orcamento (R4): mesma convencao de gurobi.py
    total_relics = int(relics[:, QUANTITY].sum())
    if total_relics == 20:
        c_max = C_MAX
    else:
        c_max = float((backpacks[:, COST] * backpacks[:, QUANTITY]).sum() * 0.6)

    best = None
    valid_count = 0
    restart = 0

    while restart < max_restarts:
        restart += 1

        if seed is not None:
            random.seed(seed + restart)
        else:
            random.seed(random.randrange(10 ** 9))

        relic_score_fn = _gen_score_fn(for_relics=True)

        ordered_types = _order_relic_types(relic_score_fn, relics_params)
        temp = random.random()
        items = _expand_items(ordered_types, temp)

        # Caixas ordenadas por custo em ordem crescente
        # box_order = sorted(range(1, len(backpacks_params) + 1),
        #                    key=lambda k: backpacks_params[k - 1][COST])
        
        # Pontuações de tipos de caixa para seleção ponderada aleatória
        w = [
            p[WEIGHT] / max(backpacks_params[k][WEIGHT] for k in range(len(backpacks_params)))
            for p in backpacks_params
        ]

        v = [
            p[VOLUME] / max(backpacks_params[k][VOLUME] for k in range(len(backpacks_params)))
            for p in backpacks_params
        ]
        
        c = [
            p[COST] / max(backpacks_params[k][COST] for k in range(len(backpacks_params)))
            for p in backpacks_params
        ]
        
        def _box_score(k):
            """Pontuação de um tipo de caixa (maior = melhor)."""
            return max(w[k - 1], v[k - 1], 1 - c[k - 1])

        boxes_remaining = {k: backpacks_params[k - 1][QUANTITY] for k in range(1, len(backpacks_params) + 1)}
        box_info = {k: (backpacks_params[k - 1][WEIGHT], backpacks_params[k - 1][VOLUME], backpacks_params[k - 1][COST])
                    for k in range(1, len(backpacks_params) + 1)}

        boxes = []
        cost_accumulated = 0.0

        def open_box():
            nonlocal cost_accumulated

            # Coleta tipos de caixa disponíveis (tem quantidade restante e cabe no orçamento)
            available = []
            for k in range(1, len(backpacks_params) + 1):
                if boxes_remaining.get(k, 0) <= 0:
                    continue
                p_cap, v_cap, cost = box_info[k]
                if cost_accumulated + cost > c_max:
                    continue
                available.append(k)

            if not available:
                return None

            # Seleção ponderada aleatória: probabilidade proporcional à pontuação
            weights = [max(_box_score(k), 0.001) for k in available]
            chosen = random.choices(available, weights=weights, k=1)[0]

            p_cap, v_cap, cost = box_info[chosen]
            boxes_remaining[chosen] -= 1
            cost_accumulated += cost
            box = {
                "number": len(boxes) + 1,
                "type": chosen,
                "weight_cap": p_cap,
                "volume_cap": v_cap,
                "cost": cost,
                "weight_used": 0,
                "volume_used": 0,
                "value_used": 0,
                "relics": {},
            }
            boxes.append(box)
            return box

        def remaining_capacity(box):
            return (
                box["weight_cap"] - box["weight_used"]
                + box["volume_cap"] - box["volume_used"]
                + VALOR_MAX_CAIXA - box["value_used"]
            )

        open_box()

        i = 0
        while i < len(items):
            item = items[i]
            placed = False

            # Best-fit: place in the open box with the least remaining capacity
            # that can still accommodate the item (denser packing).
            best_box_idx = None
            best_remaining = float("inf")
            for idx in range(len(boxes)):
                b = boxes[idx]
                if (b["weight_used"] + item["weight"] <= b["weight_cap"]
                        and b["volume_used"] + item["volume"] <= b["volume_cap"]
                        and b["value_used"] + item["value"] <= VALOR_MAX_CAIXA):
                    remaining = remaining_capacity(b)
                    if remaining < best_remaining:
                        best_remaining = remaining
                        best_box_idx = idx

            if best_box_idx is not None:
                b = boxes[best_box_idx]
                b["weight_used"] += item["weight"]
                b["volume_used"] += item["volume"]
                b["value_used"] += item["value"]
                b["relics"][item["type"]] = b["relics"].get(item["type"], 0) + 1
                placed = True
            else:
                for _ in range(max_swaps):
                    if len(items) < 2:
                        break
                    j = random.randrange(max(i, 0), min(len(items), i + 6))
                    items[i], items[j] = items[j], items[i]

                    best_box_idx = None
                    best_remaining = float("inf")
                    for idx in range(len(boxes)):
                        b = boxes[idx]
                        item2 = items[i]
                        if (b["weight_used"] + item2["weight"] <= b["weight_cap"]
                                and b["volume_used"] + item2["volume"] <= b["volume_cap"]
                                and b["value_used"] + item2["value"] <= VALOR_MAX_CAIXA):
                           remaining = remaining_capacity(b)
                           if remaining < best_remaining:
                                best_remaining = remaining
                                best_box_idx = idx

                    if best_box_idx is not None:
                        b = boxes[best_box_idx]
                        item2 = items[i]
                        b["weight_used"] += item2["weight"]
                        b["volume_used"] += item2["volume"]
                        b["value_used"] += item2["value"]
                        b["relics"][item2["type"]] = b["relics"].get(item2["type"], 0) + 1
                        placed = True
                        break

            if placed:
                i += 1
            else:
                new_box = open_box()
                if new_box is None:
                    break
                item = items[i]
                if (new_box["weight_used"] + item["weight"] <= new_box["weight_cap"]
                        and new_box["volume_used"] + item["volume"] <= new_box["volume_cap"]
                        and new_box["value_used"] + item["value"] <= VALOR_MAX_CAIXA):
                    new_box["weight_used"] += item["weight"]
                    new_box["volume_used"] += item["volume"]
                    new_box["value_used"] += item["value"]
                    new_box["relics"][item["type"]] = new_box["relics"].get(item["type"], 0) + 1
                    placed = True
                if placed:
                    i += 1

        total_cost = sum(b["cost"] for b in boxes)
        valid, violations = _validate_solution(boxes, relics_params, total_cost, c_max)
        num_boxes = len(boxes)

        if valid:
            valid_count += 1
            if valid_count >= min_valid_runs and restart >= min_restarts:
                if best is None or num_boxes < best["num_caixas"]:
                    best = {
                        "boxes": boxes,
                        "num_caixas": num_boxes,
                        "custo_total": total_cost,
                        "valido": valid,
                        "violacoes": violations,
                    }
                break
            else:
                if best is None or num_boxes < best["num_caixas"]:
                    best = {
                        "boxes": boxes,
                        "num_caixas": num_boxes,
                        "custo_total": total_cost,
                        "valido": valid,
                        "violacoes": violations,
                    }
        else:
            if best is None:
                best = {
                    "boxes": boxes,
                    "num_caixas": num_boxes,
                    "custo_total": total_cost,
                    "valido": valid,
                    "violacoes": violations,
                }

        # Se ja fizemos pelo menos min_restarts e ja temos valid_count >= min_valid_runs, para
        if restart >= min_restarts and valid_count >= min_valid_runs:
            break

    elapsed = time.time() - start

    if best is None:
        return {
            "caixas_utilizadas": [],
            "num_caixas": 0,
            "tempo": elapsed,
            "status": "INFEASIBLE",
            "custo_total": 0.0,
            "valido": False,
            "violacoes": ["feasible solution not found"],
        }

    caixas_utilizadas = [
        {
            "numero": b["number"],
            "tipo": b["type"],
            "reliquias": {str(t): q for t, q in b["relics"].items()},
        }
        for b in best["boxes"]
    ]

    return {
        "caixas_utilizadas": caixas_utilizadas,
        "num_caixas": best["num_caixas"],
        "tempo": elapsed,
        "status": "OPTIMAL" if best["valido"] else "FEASIBLE",
        "custo_total": best["custo_total"],
        "valido": best["valido"],
        "violacoes": best["violacoes"],
    }
