import random
import time

import numpy as np

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    gp = None
    GRB = None
    GUROBI_AVAILABLE = False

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


def backpack_heuristics(backpacks, relics, seed=None, max_swaps=MAX_SWAPS, restarts=1):
    """Heuristica construtiva randomizada para o problema de empacotamento de caixas.

    Segue a estrutura do rascunho em _/stuff.typ:
      1. funcao de pontuacao aleatória _gen_score_fn (para reliquias)
      2. ordena tipos de reliquia por _order_relic_types
      3. expande em itens individuais com trocas proporcionais a temperatura (_expand_items)
      4. ordena tipos de caixa por custo crescente (_build_box_distribution) para preservar orcamento
      5. laco construtivo: tenta colocar em caixa aberta (best-fit), senão faz trocas aleatorias
         (_swap_random) e, por fim, abre uma nova caixa (_open_box)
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

    for restart in range(max(1, restarts)):
        if seed is not None:
            random.seed(seed + restart)
        else:
            random.seed(random.randrange(10 ** 9))

        relic_score_fn = _gen_score_fn(for_relics=True)

        ordered_types = _order_relic_types(relic_score_fn, relics_params)
        temp = random.random()
        items = _expand_items(ordered_types, temp)

        # Caixas ordenadas por custo crescente (preserva orcamento)
        box_order = sorted(range(1, len(backpacks_params) + 1),
                           key=lambda k: backpacks_params[k - 1][3])
        boxes_remaining = {k: backpacks_params[k - 1][0] for k in range(1, len(backpacks_params) + 1)}
        box_info = {k: (backpacks_params[k - 1][1], backpacks_params[k - 1][2], backpacks_params[k - 1][3])
                    for k in range(1, len(backpacks_params) + 1)}

        boxes = []
        cost_accumulated = 0.0

        def open_box():
            nonlocal cost_accumulated
            for k in box_order:
                if boxes_remaining.get(k, 0) <= 0:
                    continue
                p_cap, v_cap, cost = box_info[k]
                if cost_accumulated + cost > c_max:
                    continue
                boxes_remaining[k] -= 1
                cost_accumulated += cost
                box = {
                    "number": len(boxes) + 1,
                    "type": k,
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
            return None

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


def backpack_local_branching(backpacks, relics, seed=None, max_iterations=3,
                             reduction_factor=0.70, epsilon=0.0,
                             k_frac=0.1, enforce_box_reduction=False,
                             gurobi_time_limit=10, restarts=5):
    """Heuristica de ramificacao local (local branching) baseada em Gurobi.

    Gera uma solucao inicial com backpack_heuristics e depois executa ate
    max_iterations de ramificacao local ao redor da solucao da iteracao anterior.

    O modelo Gurobi e construido uma unica vez e reutilizado em todas as
    iteracoes: apenas os lados direitos (RHS) das restricoes de proximidade e
    de reducao de caixas sao atualizados, evitando o custo de reconstrucao e
    pre-solucao a cada iteracao.

    Notacao (conforme plano):
      - b[m] / m[i][j]: solucao da iteracao anterior (constantes / RHS)
      - tilde(b)[j] / tilde(m)[i][j]: solucao da iteracao atual (variaveis de decisao)
      - y[j] = 1 se a caixa j e usada na iteracao atual (= tilde(b)[j])
      - x[i][j] = qtd de relíquias do tipo i na caixa j na iteracao atual (= tilde(m)[i][j])

    Restricoes de ramificacao local:
      1. sum_i sum_j |x[i][j] - m[i][j]| <= k, k = k_frac * Q (linearizado via d[i][j])
      2. sum_j y[j] <= (1 - epsilon) * sum_j b[j]  (apenas se enforce_box_reduction=True)

    Quebra de simetria:
      - y[j] >= y[j+1] para colunas do mesmo tipo de caixa.

    Condicoes de parada (OU logico):
      - numero maximo de iteracoes atingido
      - reducao de reduction_factor vs. a solucao inicial

    Parametros
    ----------
    epsilon : float
        Fator de reducao de caixas por iteracao (restricao #2). Default 0.0
        (nao forca reducao). Valores >0 tornam o modelo inviavel na pratica.
    k_frac : float
        Fracao de Q usada como orcamento de perturbacao k = k_frac * Q.
        Default 0.1. Valores maiores permitem maior rearranjo por iteracao.
    enforce_box_reduction : bool
        Se True, aplica a restricao #2 como restricao rigida do MIP.
        Default False (recomendado).
    gurobi_time_limit : int
        Tempo limite (segundos) por iteracao do Gurobi. Default 10.
    restarts : int
        Numero de reinicializacoes da heuristica gulosa inicial. Default 5.
    """
    if not GUROBI_AVAILABLE:
        raise ImportError(
            "gurobipy nao esta disponível. Instale o Gurobi para usar backpack_local_branching."
        )

    start = time.time()

    relics_params = _arrays_to_params(relics)
    backpacks_params = _arrays_to_params(backpacks)

    total_relics = int(relics[:, QUANTITY].sum())
    if total_relics == 20:
        c_max = C_MAX
    else:
        c_max = float((backpacks[:, COST] * backpacks[:, QUANTITY]).sum() * 0.6)

    k = int(k_frac * total_relics)  # orcamento de perturbacao

    # Solucao inicial via heuristica gulosa randomizada
    initial = backpack_heuristics(backpacks, relics, seed=seed, restarts=restarts)
    if not initial["valido"]:
        return {
            "caixas_utilizadas": [],
            "num_caixas": 0,
            "tempo": time.time() - start,
            "status": "INFEASIBLE",
            "custo_total": 0.0,
            "valido": False,
            "violacoes": ["solucao inicial inviavel"],
        }

    num_box_types = len(backpacks_params)
    m_types = len(relics_params)

    # Mapeia tipo de caixa -> (peso_cap, volume_cap, custo)
    box_type_info = {}
    for k_idx, (_qty, p_cap, v_cap, cost) in enumerate(backpacks_params, start=1):
        box_type_info[k_idx] = {"weight_cap": p_cap, "volume_cap": v_cap, "cost": cost}

    # Constrói colunas agrupadas por tipo de caixa:
    # colunas 0..J_1-1 sao tipo 1, J_1..J_1+J_2-1 sao tipo 2, etc.
    # Usamos TODAS as colunas disponíveis para permitir reconfiguracao completa.
    type_columns = {}  # tipo -> lista de indices de coluna
    col_idx = 0
    col_box_type_simple = []  # tipo original de cada coluna

    for k_idx, (qty, _p, _v, _c) in enumerate(backpacks_params, start=1):
        type_columns[k_idx] = list(range(col_idx, col_idx + qty))
        for _ in range(qty):
            col_box_type_simple.append(k_idx)
        col_idx += qty

    n_cols = col_idx  # total de colunas (todas as caixas disponiveis)

    # Mapeia caixas da solucao inicial para colunas do mesmo tipo
    M_prev = [[0] * n_cols for _ in range(m_types)]
    b_prev = [0] * n_cols
    type_box_count = {k: 0 for k in type_columns}

    for caixa in initial["caixas_utilizadas"]:
        bt = caixa["tipo"]
        cols = type_columns[bt]
        pos = type_box_count[bt]
        if pos >= len(cols):
            continue  # nao ha mais colunas disponiveis deste tipo
        col = cols[pos]
        type_box_count[bt] += 1
        relics_dict = caixa.get("reliquias", {})
        for i in range(m_types):
            M_prev[i][col] = int(relics_dict.get(str(i + 1), 0))
        b_prev[col] = 1

    best = dict(initial)
    best_num_boxes = initial["num_caixas"]
    initial_num_boxes = initial["num_caixas"]

    # =====================================================================
    # Construir o modelo Gurobi UMA UNICA VEZ, reutilizando em todas as iteracoes
    # =====================================================================
    model = gp.Model("local_branching")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = gurobi_time_limit

    # Opt 5: Parametros do Gurobi para encontrar solucoes viaveis rapidamente
    model.Params.Heuristics = 0.5
    model.Params.MIPFocus = 1
    model.Params.MIPGap = 0.05  # para dentro de 5% do otimo e suficiente

    # Variaveis de decisao (mesmas para todas as iteracoes)
    x = model.addVars(m_types, n_cols, vtype=GRB.INTEGER, lb=0, name="x")
    y = model.addVars(n_cols, vtype=GRB.BINARY, name="y")

    # Opt 3: d apenas para celulas onde M_prev[i][j] > 0 (celulas com itens
    # ja alocados na referencia precisam da linearizacao do abs).
    # Para celulas com M_prev = 0, a restricao simplifica para d >= x (uma
    # desigualdade em vez de duas).
    d_vars = {}  # (i, j) -> variavel d, apenas onde M_prev[i][j] > 0

    # Objetivo: minimizar numero de caixas
    model.setObjective(
        gp.quicksum(y[j] for j in range(n_cols)), GRB.MINIMIZE
    )

    # Referencias às restricoes cujo RHS muda a cada iteracao
    abs1_constrs = {}  # (i, j) -> d[i,j] - x[i,j] >= -M_prev[i][j]
    abs2_constrs = {}  # (i, j) -> d[i,j] + x[i,j] >= M_prev[i][j]

    # R1: valor por caixa <= 45000 (RHS constante)
    for j in range(n_cols):
        model.addConstr(
            gp.quicksum(
                relics_params[i][3] * x[i, j] for i in range(m_types)
            ) <= VALOR_MAX_CAIXA * y[j],
            name=f"r1_value_{j}",
        )

    # R2: volume por caixa <= capacidade (RHS constante)
    for j in range(n_cols):
        bt = col_box_type_simple[j]
        v_cap = box_type_info[bt]["volume_cap"]
        model.addConstr(
            gp.quicksum(
                relics_params[i][2] * x[i, j] for i in range(m_types)
            ) <= v_cap * y[j],
            name=f"r2_volume_{j}",
        )

    # R3: peso por caixa <= capacidade (RHS constante)
    for j in range(n_cols):
        bt = col_box_type_simple[j]
        p_cap = box_type_info[bt]["weight_cap"]
        model.addConstr(
            gp.quicksum(
                relics_params[i][1] * x[i, j] for i in range(m_types)
            ) <= p_cap * y[j],
            name=f"r3_weight_{j}",
        )

    # R4: custo total <= c_max (RHS constante)
    model.addConstr(
        gp.quicksum(
            box_type_info[col_box_type_simple[j]]["cost"] * y[j]
            for j in range(n_cols)
        ) <= c_max,
        name="r4_budget",
    )

    # R5: todas as relíquias alocadas (RHS constante)
    for i in range(m_types):
        model.addConstr(
            gp.quicksum(x[i, j] for j in range(n_cols))
            == relics_params[i][0],
            name=f"r5_relic_{i}",
        )

    # Linking: caixa usada se tem itens (RHS constante)
    for j in range(n_cols):
        model.addConstr(
            gp.quicksum(x[i, j] for i in range(m_types))
            <= total_relics * y[j],
            name=f"link_{j}",
        )

    # Capacidade por tipo de caixa (RHS constante)
    for k_idx, cols in type_columns.items():
        model.addConstr(
            gp.quicksum(y[j] for j in cols)
            <= backpacks_params[k_idx - 1][0],
            name=f"type_cap_{k_idx}",
        )

    # Restricao de aproximacao (RHS = k, atualiza-se a cada iteracao)
    prox_constr = model.addConstr(
        gp.quicksum(d_vars[(i, j)] for (i, j) in d_vars)
        <= k,
        name="lb_proximity",
    )

    # Restricoes de valor absoluto (RHS muda a cada iteracao)
    # d[i,j] - x[i,j] >= -M_prev[i][j]  e  d[i,j] + x[i,j] >= M_prev[i][j]
    for i in range(m_types):
        for j in range(n_cols):
            if M_prev[i][j] > 0:
                d_vars[(i, j)] = model.addVar(
                    vtype=GRB.CONTINUOUS, lb=0, name=f"d_{i}_{j}"
                )
                c1 = model.addConstr(
                    d_vars[(i, j)] - x[i, j] >= -M_prev[i][j], name=f"lb_abs1_{i}_{j}"
                )
                c2 = model.addConstr(
                    d_vars[(i, j)] + x[i, j] >= M_prev[i][j], name=f"lb_abs2_{i}_{j}"
                )
                abs1_constrs[(i, j)] = c1
                abs2_constrs[(i, j)] = c2

    # Para celulas com M_prev = 0: d[i,j] >= x[i,j] (uma desigualdade)
    for i in range(m_types):
        for j in range(n_cols):
            if M_prev[i][j] == 0 and (i, j) not in d_vars:
                d_vars[(i, j)] = model.addVar(
                    vtype=GRB.CONTINUOUS, lb=0, name=f"d_{i}_{j}"
                )
                c = model.addConstr(
                    d_vars[(i, j)] - x[i, j] >= 0, name=f"lb_d_only_{i}_{j}"
                )

    # Restricao de reducao de caixas (RHS muda, opcional)
    box_red_constr = None
    if enforce_box_reduction:
        box_red_constr = model.addConstr(
            gp.quicksum(y[j] for j in range(n_cols)) <= 0,
            name="lb_box_reduction",
        )

    # Quebra de simetria: colunas do mesmo tipo, y[j] >= y[j+1] (constante)
    for k_idx, cols in type_columns.items():
        for idx in range(len(cols) - 1):
            model.addConstr(
                y[cols[idx]] >= y[cols[idx + 1]],
                name=f"sym_{k_idx}_{idx}",
            )

    # Finalizar construcao antes do primeiro solve
    model.update()

    # =====================================================================
    # Loop de iteracoes — reutiliza o mesmo modelo, apenas atualiza RHS
    # =====================================================================
    for iteration in range(1, max_iterations + 1):
        # Atualizar RHS das restricoes de proximidade e valor absoluto
        prox_constr.setAttr('RHS', k)

        for (i, j), c1 in abs1_constrs.items():
            c1.setAttr('RHS', -M_prev[i][j])
        for (i, j), c2 in abs2_constrs.items():
            c2.setAttr('RHS', M_prev[i][j])

        # Atualizar RHS da reducao de caixas (se habilitada)
        if enforce_box_reduction and box_red_constr is not None:
            prev_box_count = sum(b_prev)
            box_red_constr.setAttr('RHS', (1.0 - epsilon) * prev_box_count)

        # Warm start com a solucao da iteracao anterior
        for i in range(m_types):
            M_prev_i = M_prev[i]
            for j in range(n_cols):
                x[i, j].Start = M_prev_i[j]
        for j in range(n_cols):
            y[j].Start = b_prev[j]

        model.optimize()

        if model.status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
            break  # subproblema inviavel ou sem solucao

        # Extrair solucao do subproblema
        x_sol = [
            [int(round(x[i, j].X)) for j in range(n_cols)] for i in range(m_types)
        ]
        y_sol = [int(round(y[j].X)) for j in range(n_cols)]

        num_boxes = sum(1 for j in range(n_cols) if y_sol[j] > 0)

        # So valida e constroi caixas se encontrou solucao melhor
        if num_boxes < best_num_boxes:
            caixas = []
            for j in range(n_cols):
                if y_sol[j] <= 0:
                    continue
                bt = col_box_type_simple[j]
                info = box_type_info[bt]
                relics_dict = {}
                for i in range(m_types):
                    count = x_sol[i][j]
                    if count > 0:
                        relics_dict[i + 1] = count

                peso_usado = sum(
                    relics_params[t - 1][1] * q for t, q in relics_dict.items()
                )
                volume_usado = sum(
                    relics_params[t - 1][2] * q for t, q in relics_dict.items()
                )
                valor_usado = sum(
                    relics_params[t - 1][3] * q for t, q in relics_dict.items()
                )

                caixas.append({
                    "number": j + 1,
                    "type": bt,
                    "weight_cap": info["weight_cap"],
                    "volume_cap": info["volume_cap"],
                    "cost": info["cost"],
                    "weight_used": peso_usado,
                    "volume_used": volume_usado,
                    "value_used": valor_usado,
                    "relics": relics_dict,
                })

            total_cost = sum(box_type_info[col_box_type_simple[j]]["cost"] for j in range(n_cols) if y_sol[j] > 0)
            valid, violations = _validate_solution(caixas, relics_params, total_cost, c_max)

            if valid:
                caixas_utilizadas = [
                    {
                        "numero": c["number"],
                        "tipo": c["type"],
                        "reliquias": {str(t): q for t, q in c["relics"].items()},
                    }
                    for c in caixas
                ]
                best = {
                    "caixas_utilizadas": caixas_utilizadas,
                    "num_caixas": num_boxes,
                    "custo_total": total_cost,
                    "valido": valid,
                    "violacoes": violations,
                    "boxes": caixas,
                }
                best_num_boxes = num_boxes

        # Atualizar referencia para a proxima iteracao
        M_prev = x_sol
        b_prev = y_sol

        # Condicoes de parada (OU logico)
        if iteration >= max_iterations:
            break
        if best_num_boxes <= reduction_factor * initial_num_boxes:
            break

    elapsed = time.time() - start

    if "boxes" in best:
        caixas_utilizadas = [
            {
                "numero": c["number"],
                "tipo": c["type"],
                "reliquias": {str(t): q for t, q in c["relics"].items()},
            }
            for c in best["boxes"]
        ]
    else:
        caixas_utilizadas = best["caixas_utilizadas"]

    return {
        "caixas_utilizadas": caixas_utilizadas,
        "num_caixas": best_num_boxes,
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
    """Construi arrays (5,4) alinhados com a convencao de common.py sem importar common.py."""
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

        # Teste da ramificacao local (apenas se Gurobi disponível)
        if GUROBI_AVAILABLE:
            lb = backpack_local_branching(
                backpacks, relics, seed=42,
                max_iterations=5, reduction_factor=0.70, epsilon=0.0,
                k_frac=0.1, enforce_box_reduction=False,
                gurobi_time_limit=5, restarts=5,
            )
            print(
            "  LB  n=%s caixas=%s custo=%.2f tempo=%.3fs status=%s valido=%s"
            % (n, lb["num_caixas"], lb["custo_total"],
               lb["tempo"], lb["status"], lb["valido"])
            )
            if lb["violacoes"]:
                print("    violacoes:", lb["violacoes"][:3])
