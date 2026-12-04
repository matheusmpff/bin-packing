import sys
import time

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    gp = None
    GRB = None
    GUROBI_AVAILABLE = False

from src.heuristics.greedy import (
    _arrays_to_params,
    _validate_solution,
    VALOR_MAX_CAIXA,
    C_MAX,
    QUANTITY,
    COST,
)


def backpack_local_branching(backpacks, relics, seed=None, max_iterations=1,
                             reduction_factor=0.70, epsilon=0.0,
                             k_frac=0.25, enforce_box_reduction=False,
                             gurobi_time_limit=5,
                             min_restarts=3, max_restarts=20,
                             mip_gap=0.10):
    """Heuristica de ramificacao local (local branching) baseada em Gurobi.

    Gera uma solucao inicial com backpack_greedy e depois executa ate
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
    backpacks : np.ndarray, shape (5, 4)
        Colunas: QUANTITY, WEIGHT, VOLUME, COST por tipo de caixa.
    relics : np.ndarray, shape (5, 4)
        Colunas: QUANTITY, WEIGHT, VOLUME, COST (valor) por tipo de relíquia.
    seed : int ou None
        Semente do gerador aleatório para reprodutibilidade.
    max_iterations : int
        Numero máximo de iteracoes de ramificacao local. Default 3.
    reduction_factor : float
        Fator de reducao alvo vs. a solucao inicial (condicao de parada).
        Default 0.70 (pare se usar <= 70% das caixas iniciais).
    epsilon : float
        Fator de reducao de caixas por iteracao (restricao #2). Default 0.0
        (nao forca reducao). Valores >0 tornam o modelo inviavel na pratica.
    k_frac : float
        Fracao de Q usada como orcamento de perturbacao k = k_frac * Q.
        Default 1.0 (permitir rearranjo total na primeira iteracao quando a
        solucao inicial nao e valida).
    enforce_box_reduction : bool
        Se True, aplica a restricao #2 como restricao rigida do MIP.
        Default False (recomendado).
    gurobi_time_limit : int
        Tempo limite (segundos) por iteracao do Gurobi. Default 5.
    min_restarts : int
        Numero mínimo de reinicializacoes da heuristica gulosa. Default 3.
    max_restarts : int
        Numero máximo de reinicializacoes da heuristica gulosa. Default 10.
    mip_gap : float
        Gap de aceitabilidade do MIP. Default 0.10 (10%).
        Valor maior = solucao mais rapida, menos otima.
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

    from src.heuristics.greedy import backpack_greedy as _greedy

    initial = _greedy(backpacks, relics, seed=seed,
                      min_restarts=min_restarts, max_restarts=max_restarts)

    m_types = len(relics_params)

    # Se a solucao inicial nao e valida (ex: relíquias nao colocadas),
    # aumentar o orcamento de perturbacao para permitir reposicionamento livre
    if not initial.get("valido", False):
        k = total_relics
    else:
        k = int(k_frac * total_relics)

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

    for caixa in initial.get("caixas_utilizadas", []):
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
    best_num_boxes = initial.get("num_caixas", sum(b_prev))
    initial_num_boxes = initial.get("num_caixas", sum(b_prev))

    # Se a solucao inicial nao e valida (ex: relíquias nao colocadas),
    # definimos k alto para permitir reposicionamento livre na primeira iteracao
    if not initial.get("valido", False):
        k = total_relics  # permite mover qualquer quantidade na primeira iteracao

    best["valido"] = False  # marca como nao validado ate o LB tentar

    # =====================================================================
    # Construir o modelo Gurobi UMA UNICA VEZ, reutilizando em todas as iteracoes
    # =====================================================================
    model = gp.Model("local_branching")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = gurobi_time_limit

    # Parametros do Gurobi para encontrar solucoes viaveis rapidamente
    model.Params.Heuristics = 0.5
    model.Params.MIPFocus = 1
    model.Params.MIPGap = mip_gap
    model.Params.SolutionLimit = 1  # pare apos encontrar primeira solucao viavel

    # Variaveis de decisao (mesmas para todas as iteracoes)
    x = model.addVars(m_types, n_cols, vtype=GRB.INTEGER, lb=0, name="x")
    y = model.addVars(n_cols, vtype=GRB.BINARY, name="y")

    # d apenas para celulas onde M_prev[i][j] > 0 (celulas com itens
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

        # Warm start com a solucao da iteracao anterior (sempre que valida)
        if initial.get("valido", False):
            for i in range(m_types):
                M_prev_i = M_prev[i]
                for j in range(n_cols):
                    x[i, j].Start = M_prev_i[j]
            for j in range(n_cols):
                y[j].Start = b_prev[j]

        model.optimize()

        print(f"DEBUG: Gurobi status={model.status}, SolCount={model.SolCount}", file=sys.stderr)

        # Se o Gurobi nao encontrou nenhuma solucao viavel, parar
        if model.SolCount == 0:
            break

        # Extrair solucao do subproblema
        # Se o modelo nao encontrou nenhuma solucao viavel, x[i,j].X nao esta disponivel
        x_sol = []
        for i in range(m_types):
            row = []
            for j in range(n_cols):
                try:
                    row.append(int(round(x[i, j].X)))
                except (AttributeError, ValueError):
                    row.append(0)
            x_sol.append(row)
        y_sol = []
        for j in range(n_cols):
            try:
                y_sol.append(int(round(y[j].X)))
            except (AttributeError, ValueError):
                y_sol.append(0)

        num_boxes = sum(1 for j in range(n_cols) if y_sol[j] > 0)

        # So valida e constroi caixas se encontrou solucao melhor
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

        # Aceita se:
        # 1. Eh valida e (e melhor que best OU best eh invalido)
        # 2. Nao eh valida mas best tambem nao eh valida e tem menos caixas
        if valid:
            accept = False
            if not best.get("valido", False):
                # Best e invalido, aceita qualquer solucao valida
                accept = True
            elif num_boxes < best_num_boxes:
                # Best e valida, so aceita se for melhor
                accept = True

            if accept:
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
