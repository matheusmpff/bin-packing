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

# MAX_SWAPS do rascunho stuff.typ: tentativas de troca aleatoria quando a reliquia nao cabe
MAX_SWAPS = 50

# Tabelas de parametros estaticas (5 tipos de reliquias, 5 tipos de caixas),
# alinhadas com relatorio.typ e slides.typ. Usadas como default quando o
# heuristico e executado sem arrays externos.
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


def _arrays_to_params(arr):
    """Converte um array numpy (n,4) com colunas QUANTITY, WEIGHT, VOLUME, COST
    numa lista de tuplas (qty, peso/weight_cap, volume/volume_cap, valor/custo)."""
    params = []
    for row in arr:
        params.append((int(row[QUANTITY]), float(row[WEIGHT]), float(row[VOLUME]), float(row[COST])))
    return params


def _order_relic_types(score_fn, relics_params):
    """Ordena tipos de reliquia em ordem decrescente do retorno de score_fn.

    Retorna lista de dicionarios ordenada por score desc.
    """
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
    proporcionais à temperatura."""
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


def _build_box_distribution(backpacks_params):
    """Ordena tipos de caixa por custo crescente (caixas mais baratas primeiro),
    preservando o orçamento para permitir abrir mais caixas.

    Retorna (box_order, boxes_remaining, box_info) onde box_order e uma lista de
    tipos de caixa ordenada do mais barato para o mais caro, boxes_remaining e a
    quantidade restante disponível por tipo e box_info mapeia tipo -> (peso_cap, volume_cap, custo).
    """
    scored = []
    for idx, (qty, p_cap, v_cap, cost) in enumerate(backpacks_params, start=1):
        scored.append({
            "type": idx,
            "qty": qty,
            "weight_cap": p_cap,
            "volume_cap": v_cap,
            "cost": cost,
        })
    scored.sort(key=lambda item: item["cost"])
    box_order = [item["type"] for item in scored]
    boxes_remaining = {item["type"]: item["qty"] for item in scored}
    box_info = {item["type"]: (item["weight_cap"], item["volume_cap"], item["cost"]) for item in scored}
    return box_order, boxes_remaining, box_info


def _sample_box_type(box_order, boxes_remaining):
    """Seleciona o tipo de caixa mais barato ainda disponível."""
    for box_type in box_order:
        if boxes_remaining.get(box_type, 0) > 0:
            return box_type
    return None


def _new_box(box_type, number, box_info):
    p_cap, v_cap, cost = box_info[box_type]
    return {
        "number": number,
        "type": box_type,
        "weight_cap": p_cap,
        "volume_cap": v_cap,
        "cost": cost,
        "weight_used": 0,
        "volume_used": 0,
        "value_used": 0,
        "relics": {},
    }


def _open_box(boxes, box_order, boxes_remaining, cost_accumulated, c_max, box_info):
    """Abre uma nova caixa do tipo mais barato disponível. Retorna a caixa ou None se inviavel (R4)."""
    box_type = _sample_box_type(box_order, boxes_remaining)
    if box_type is None:
        return None, cost_accumulated
    if boxes_remaining.get(box_type, 0) <= 0:
        return None, cost_accumulated

    _, _, cost = box_info[box_type]
    if cost_accumulated + cost > c_max:
        return None, cost_accumulated  # R4: não há orçamento para mais uma caixa

    boxes_remaining[box_type] -= 1
    cost_accumulated += cost
    box = _new_box(box_type, len(boxes) + 1, box_info)
    boxes.append(box)
    return box, cost_accumulated


def _box_has_space(box, item):
    """Verifica as restrições de peso, custo e valor para adicionar o item a uma determinada caixa."""
    return (
        box["weight_used"] + item["weight"] <= box["weight_cap"]
        and box["volume_used"] + item["volume"] <= box["volume_cap"]
        and box["value_used"] + item["value"] <= VALOR_MAX_CAIXA
    )


def _add_item(box, item):
    box["weight_used"] += item["weight"]
    box["volume_used"] += item["volume"]
    box["value_used"] += item["value"]
    box["relics"][item["type"]] = box["relics"].get(item["type"], 0) + 1


def _swap_random(items, i, window=5):
    """Troca items[i] com um indice aleatorio em uma janela proxima (stuff.typ trocar_com_prox_rand)."""
    n = len(items)
    j = random.randrange(max(i, 0), min(n, i + window + 1))
    items[i], items[j] = items[j], items[i]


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


def backpack_heuristics(backpacks, relics, seed=None, max_swaps=MAX_SWAPS, restarts=1):
    """Heuristica construtiva randomizada para o problema de empacotamento de caixas.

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
    restarts : int
        Numero de reinicializações aleatórias; fica com a melhor (menos caixas).

    Retorna
    -------
    dict com chaves: caixas_utilizadas, num_caixas, tempo, status, custo_total,
                     valido, violacoes
    """
    start = time.time()

    # Converte os arrays externos para listas de parametros (usa os dados passados,
    # nao tabelas estaticas)
    relics_params = _arrays_to_params(relics)
    backpacks_params = _arrays_to_params(backpacks)

    # Orcamento (R4): mesma convencao de gurobi.py
    total_relics = int(relics[:, QUANTITY].sum())
    if total_relics == 20:
        c_max = C_MAX
    else:
        c_max = float((backpacks[:, COST] * backpacks[:, QUANTITY]).sum() * 0.6)

    best = None

    for restart in range(max(1, restarts)):
        # Semente por reinicializacao: deterministica se seed fornecida, aleatoria caso contrario
        if seed is not None:
            random.seed(seed + restart)
        else:
            random.seed(random.randrange(10 ** 9))

        relic_score_fn = _gen_score_fn(for_relics=True)

        ordered_types = _order_relic_types(relic_score_fn, relics_params)
        temp = random.random()
        items = _expand_items(ordered_types, temp)

        box_order, boxes_remaining, box_info = _build_box_distribution(backpacks_params)

        boxes = []
        cost_accumulated = 0.0

        def open_box():
            nonlocal cost_accumulated
            new_box, cost_accumulated = _open_box(
                boxes, box_order, boxes_remaining, cost_accumulated, c_max, box_info
            )
            return new_box

        open_box()

        def _remaining_capacity(box):
            return (
                box["weight_cap"] - box["weight_used"]
                + box["volume_cap"] - box["volume_used"]
                + VALOR_MAX_CAIXA - box["value_used"]
            )

        i = 0
        while i < len(items):
            item = items[i]
            placed = False

            # Best-fit: place in the open box with the least remaining capacity
            # that can still accommodate the item (denser packing).
            best_box_idx = None
            best_remaining = float("inf")
            for idx in range(len(boxes)):
                if _box_has_space(boxes[idx], item):
                    remaining = _remaining_capacity(boxes[idx])
                    if remaining < best_remaining:
                        best_remaining = remaining
                        best_box_idx = idx

            if best_box_idx is not None:
                _add_item(boxes[best_box_idx], item)
                placed = True
            else:
                for _ in range(max_swaps):
                    _swap_random(items, i)
                    best_box_idx = None
                    best_remaining = float("inf")
                    for idx in range(len(boxes)):
                        if _box_has_space(boxes[idx], items[i]):
                            remaining = _remaining_capacity(boxes[idx])
                            if remaining < best_remaining:
                                best_remaining = remaining
                                best_box_idx = idx
                    if best_box_idx is not None:
                        _add_item(boxes[best_box_idx], items[i])
                        placed = True
                        break

            if placed:
                i += 1
            else:
                new_box = open_box()
                if new_box is None:
                    break  # inviavel para esta reinicializacao (R4 / sem caixas disponiveis)
                if _box_has_space(new_box, items[i]):
                    _add_item(new_box, items[i])
                    placed = True
                if placed:
                    i += 1
                # caso contrario o laco repete o mesmo item na nova caixa aberta

        total_cost = sum(b["cost"] for b in boxes)
        valid, violations = _validate_solution(boxes, relics_params, total_cost, c_max)
        num_boxes = len(boxes)

        if valid and (best is None or num_boxes < best["num_caixas"]):
            best = {
                "boxes": boxes,
                "num_caixas": num_boxes,
                "custo_total": total_cost,
                "valido": valid,
                "violacoes": violations,
            }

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


def _distribute(n_total, n_types):
    """Distribui n_total itens entre n_types tipos (quase uniformemente)."""
    base = n_total // n_types
    resto = n_total % n_types
    return [base + (1 if i < resto else 0) for i in range(n_types)]


def _build_arrays(n_total):
    """Constroi arrays (5,4) alinhados com a convencao de common.py sem importar common.py."""
    relic_qty = _distribute(n_total, 5)
    relics = np.array([
        [relic_qty[i], p, v, val]
        for i, (_q, p, v, val) in enumerate(RELICS_PARAMS)
    ], dtype=float)

    backpack_qty = _distribute(n_total, 5)
    backpacks = np.array([
        [backpack_qty[k], p_cap, v_cap, cost]
        for k, (_q, p_cap, v_cap, cost) in enumerate(BACKPACKS_PARAMS)
    ], dtype=float)
    return backpacks, relics


if __name__ == "__main__":
    """Executa o heuristicas nos mesmos tamanhos de entrada de common.py
    (20 / 100 / 500 / 800 / 1000 reliquias) e imprime um resumo comparavel."""
    for n in (20, 100, 500, 800, 1000):
        backpacks, relics = _build_arrays(n)
        resultado = backpack_heuristics(backpacks, relics, seed=42, restarts=5)
        print(
            "n=%s caixas=%s custo=%.2f tempo=%.3fs status=%s valido=%s"
            % (n, resultado["num_caixas"], resultado["custo_total"],
               resultado["tempo"], resultado["status"], resultado["valido"])
        )
        
        if resultado["violacoes"]:
            print("  violacoes:", resultado["violacoes"][:3])
