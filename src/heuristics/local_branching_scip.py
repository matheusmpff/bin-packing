import sys
import time

try:
    from pyscipopt import Model, quicksum
    SCIP_AVAILABLE = True
except ImportError:
    Model = None
    quicksum = None
    SCIP_AVAILABLE = False

from src.heuristics.util import (
    QUANTITY, WEIGHT, VOLUME, COST,
    VALOR_MAX_CAIXA, C_MAX,
    arrays_to_params, compute_c_max, validate_solution,
    caixas_utilizadas_from_boxes, build_result,
)


def _map_solution_to_columns(caixas_utilizadas, backpacks_params, relics_params, n_cols):
    """Mapeia uma solução (lista de caixas) para as matrizes M_prev e b_prev.

    Retorna (M_prev[m][n_cols], b_prev[n_cols]).

    Cada caixa da solução é alocada a uma coluna disponível do mesmo tipo de
    caixa, respeitando a quantidade máxima de cada tipo.
    """
    m_types = len(relics_params)
    M_prev = [[0] * n_cols for _ in range(m_types)]
    b_prev = [0] * n_cols

    type_columns = {}
    col_box_type = []
    col_idx = 0
    for k_idx, (qty, _p, _v, _c) in enumerate(backpacks_params, start=1):
        type_columns[k_idx] = list(range(col_idx, col_idx + qty))
        for _ in range(qty):
            col_box_type.append(k_idx)
        col_idx += qty

    type_box_count = {k: 0 for k in type_columns}
    for caixa in caixas_utilizadas:
        bt = caixa["tipo"]
        cols = type_columns.get(bt, [])
        pos = type_box_count.get(bt, 0)
        if pos >= len(cols):
            continue
        col = cols[pos]
        type_box_count[bt] = pos + 1
        relics_dict = caixa.get("reliquias", {})
        for i in range(m_types):
            M_prev[i][col] = int(relics_dict.get(str(i + 1), relics_dict.get(i + 1, 0)))
        b_prev[col] = 1

    return M_prev, b_prev, col_box_type


def backpack_local_branching_scip(backpacks, relics, seed=None, max_iterations=5,
                                  reduction_factor=0.70, epsilon=0.1,
                                  k_frac=0.25, enforce_box_reduction=True,
                                  scip_time_limit=3,
                                  scip_time_limit_invalid=10,
                                  min_restarts=3, max_restarts=20, mip_gap=0.20,
                                  time_limit=None, heuristic="best_fit", c_max=None,
                                  n_threads=1):
    """Heurística de ramificação local (local branching) baseada em SCIP.

    Gera uma solução inicial com backpack_greedy e depois executa até
    max_iterações de ramificação local ao redor da solução anterior.

    O modelo SCIP é reconstruído a cada iteração com os lados direitos (RHS)
    atualizados das restrições de proximidade e de valor absoluto.

    Notação:
      - M[i][j] / b[j]: solução de referência (constantes)
      - x[i][j] / y[j]: solução da iteração atual (variáveis de decisão)
      - d[i][j] >= |x[i][j] - M[i][j| (apenas onde M[i][j] > 0)

    Restrições de ramificação local:
      1. sum_{i,j : M[i][j]>0} d[i][j] <= k, k = k_frac * Q
      2. sum_j y[j] <= (1 - epsilon) * best_num_boxes  (ativa por padrão;
         desativada quando a solução gulosa inicial é inviável)

    Se a solução inicial (greedy) não for válida, k é definido como Q na
    primeira iteração (vizinhança ampla para alcançar viabilidade) e depois
    encolhido para k_frac * Q (polimento local).

    Parâmetros
    ----------
    backpacks : np.ndarray, shape (n_types, 4)
    relics : np.ndarray, shape (n_types, 4)
    seed : int ou None
    max_iterations : int
        Número máximo de iterações de ramificação local.
    reduction_factor : float
        Fator de redução alvo vs. solução inicial (condição de parada antecipada).
    epsilon : float
        Fração de redução de caixas por iteração (ex: 0.1 = 10% menos caixas
        do que a melhor solução encontrada até agora). Default 0.1.
    k_frac : float
        Fracão de Q usada como orçamento de perturbação k = k_frac * Q.
        Default 0.25.
    enforce_box_reduction : bool
        Se True, aplica a restrição de redução de caixas a cada iteração.
        Default True.
    scip_time_limit : int
        Tempo limite (s) por iteração do SCIP quando a melhor solução
        já é válida. Default 3.
    scip_time_limit_invalid : int
        Tempo limite (s) por iteração do SCIP quando a melhor solução
        ainda é inválida. Default 10.
    min_restarts / max_restarts : int
        Controle de reinicializações da heurística gulosa.
    mip_gap : float
        Gap de aceitabilidade do MIP. Default 0.20 (20%).
    time_limit : float ou None
        Tempo limite total (s) para a heurística de ramificação local.
    heuristic : str
        Heurística de ordenação de itens usada pela solução gulosa inicial.
    c_max : float ou None
        Orçamento total (R4). Se None, usa a convenção padrão
        (0.6 * custo total de todas as caixas disponíveis).
    n_threads : int
        Número de threads usadas pelo SCIP. Default 1.
    """
    if not SCIP_AVAILABLE:
        raise ImportError(
            "pyscipopt nao esta disponível. Instale o SCIP para usar backpack_local_branching_scip."
        )

    start = time.time()

    relics_params = arrays_to_params(relics)
    backpacks_params = arrays_to_params(backpacks)
    if c_max is None:
        c_max = compute_c_max(backpacks, relics)

    total_relics = int(relics[:, QUANTITY].sum())
    m_types = len(relics_params)

    from src.heuristics.greedy import backpack_greedy as _greedy

    initial = _greedy(backpacks, relics, seed=seed, heuristic=heuristic,
                      min_restarts=min_restarts, max_restarts=max_restarts,
                      c_max=c_max)

    # Colunas: todas as caixas disponíveis (agrupadas por tipo)
    type_columns = {}
    col_box_type = []
    col_idx = 0
    for k_idx, (qty, _p, _v, _c) in enumerate(backpacks_params, start=1):
        type_columns[k_idx] = list(range(col_idx, col_idx + qty))
        for _ in range(qty):
            col_box_type.append(k_idx)
        col_idx += qty
    n_cols = col_idx

    box_type_info = {}
    for k_idx, (_qty, p_cap, v_cap, cost) in enumerate(backpacks_params, start=1):
        box_type_info[k_idx] = {"weight_cap": p_cap, "volume_cap": v_cap, "cost": cost}

    # Referência: solução gulosa. Se a gulosa não for válida, ainda usamos
    # ela como ponto de partida (warm start) para o MIP, mas com k = Q
    # (vizinhança total) para que o MIP não fique preso perto de uma
    # solução inválida.
    if not initial.get("valido", False):
        M_prev, b_prev, col_box_type = _map_solution_to_columns(
            initial.get("caixas_utilizadas", []), backpacks_params, relics_params, n_cols)
        initial_num_boxes = int(initial.get("num_caixas", sum(b_prev)))
        k = float(total_relics)
    else:
        M_prev, b_prev, col_box_type = _map_solution_to_columns(
            initial.get("caixas_utilizadas", []), backpacks_params, relics_params, n_cols)
        initial_num_boxes = int(initial.get("num_caixas", sum(b_prev)))
        k = float(max(1.0, k_frac * total_relics))

    best = dict(initial)
    best_num_boxes = initial_num_boxes
    scip_improved = False

    # =====================================================================
    # Loop de iterações — reconstruir o modelo SCIP a cada iteração
    # (SCIP não suporta alteração direta de RHS de restrições)
    # =====================================================================
    iteration = 0
    no_improve_count = 0
    while iteration < max_iterations:
        iteration += 1

        if time_limit is not None and (time.time() - start) > time_limit:
            break

        # Construir o modelo SCIP desta iteração
        model = Model("local_branching")
        model.hideOutput()
        model.setParam("parallel/maxnthreads", n_threads)

        # Limite de tempo por iteração
        current_tl = (scip_time_limit_invalid
                      if not best.get("valido", False)
                      else scip_time_limit)
        model.setParam("limits/time", current_tl)

        # Gap do MIP
        model.setParam("limits/gap", mip_gap)

        # Limite de soluções (parar após primeira viável)
        # model.setParam("limits/solutions", 1)

        # Variáveis de decisão
        x = {}
        for i in range(m_types):
            for j in range(n_cols):
                x[i, j] = model.addVar(
                    vtype="I", lb=0, name=f"x_{i}_{j}")
        y = {}
        for j in range(n_cols):
            y[j] = model.addVar(vtype="B", name=f"y_{j}")

        # Objetivo: minimizar número de caixas
        model.setObjective(quicksum(y[j] for j in range(n_cols)))
        model.setMinimize()

        # R1: valor por caixa
        for j in range(n_cols):
            bt = col_box_type[j]
            model.addCons(
                quicksum(relics_params[i][3] * x[i, j] for i in range(m_types))
                <= VALOR_MAX_CAIXA * y[j],
                name=f"r1_value_{j}",
            )

        # R2: volume
        for j in range(n_cols):
            bt = col_box_type[j]
            v_cap = box_type_info[bt]["volume_cap"]
            model.addCons(
                quicksum(relics_params[i][2] * x[i, j] for i in range(m_types))
                <= v_cap * y[j],
                name=f"r2_volume_{j}",
            )

        # R3: peso
        for j in range(n_cols):
            bt = col_box_type[j]
            p_cap = box_type_info[bt]["weight_cap"]
            model.addCons(
                quicksum(relics_params[i][1] * x[i, j] for i in range(m_types))
                <= p_cap * y[j],
                name=f"r3_weight_{j}",
            )

        # R4: orçamento
        model.addCons(
            quicksum(box_type_info[col_box_type[j]]["cost"] * y[j]
                     for j in range(n_cols)) <= c_max,
            name="r4_budget",
        )

        # R5: todas as relíquias alocadas
        for i in range(m_types):
            model.addCons(
                quicksum(x[i, j] for j in range(n_cols))
                == relics_params[i][0],
                name=f"r5_relic_{i}",
            )

        # Linking
        for j in range(n_cols):
            model.addCons(
                quicksum(x[i, j] for i in range(m_types))
                <= total_relics * y[j],
                name=f"link_{j}",
            )

        # Capacidade por tipo de caixa
        for k_idx, cols in type_columns.items():
            model.addCons(
                quicksum(y[j] for j in cols)
                <= backpacks_params[k_idx - 1][0],
                name=f"type_cap_{k_idx}",
            )

        # d + valor absoluto apenas onde M_prev[i][j] > 0
        d_vars = {}
        prox_terms = []
        for i in range(m_types):
            for j in range(n_cols):
                if M_prev[i][j] > 0:
                    d_vars[(i, j)] = model.addVar(
                        vtype="C", lb=0, name=f"d_{i}_{j}")
                    prox_terms.append(d_vars[(i, j)])
                    model.addCons(
                        d_vars[(i, j)] - x[i, j] >= -M_prev[i][j],
                        name=f"lb_abs1_{i}_{j}",
                    )
                    model.addCons(
                        d_vars[(i, j)] + x[i, j] >= M_prev[i][j],
                        name=f"lb_abs2_{i}_{j}",
                    )

        # Restrição de proximidade: sum d <= k
        model.addCons(
            quicksum(prox_terms) <= k,
            name="lb_proximity",
        )

        # Restrição de redução de caixas
        box_red_rhs = float(total_relics)
        if enforce_box_reduction and best.get("valido", False):
            box_red_rhs = float((1.0 - epsilon) * best_num_boxes)
        if enforce_box_reduction:
            model.addCons(
                quicksum(y[j] for j in range(n_cols)) <= box_red_rhs,
                name="lb_box_reduction",
            )

        # Quebra de simetria
        for k_idx, cols in type_columns.items():
            for idx in range(len(cols) - 1):
                model.addCons(
                    y[cols[idx]] >= y[cols[idx + 1]],
                    name=f"sym_{k_idx}_{idx}",
                )

        model.optimize()

        if model.getNSols() == 0:
            # Não há solução viável na vizinhança
            if best.get("valido", False):
                # Com solução válida, a proximidade restringe o espaço;
                # alargar k uma ou duas vezes pode ajudar.
                if k >= total_relics:
                    break
                k = min(float(total_relics), k * 2.0 + 1.0)
            # Quando ainda é inválida, k já é total_relics (sem restrição de
            # proximidade); tente novamente na próxima iteração.
            no_improve_count += 1
            if no_improve_count >= 3:
                break
            continue

        # Extrair solução — usar a melhor solução inteira encontrada pelo SCIP
        best_sol = model.getBestSol()
        x_sol = [[int(round(model.getSolVal(best_sol, x[i, j]))) for j in range(n_cols)]
                 for i in range(m_types)]
        y_sol = [int(round(model.getSolVal(best_sol, y[j]))) for j in range(n_cols)]

        caixas = []
        for j in range(n_cols):
            if y_sol[j] <= 0:
                continue
            bt = col_box_type[j]
            info = box_type_info[bt]
            relics_dict = {}
            for i in range(m_types):
                count = x_sol[i][j]
                if count > 0:
                    relics_dict[i + 1] = count

            peso_usado = sum(relics_params[t - 1][1] * q for t, q in relics_dict.items())
            volume_usado = sum(relics_params[t - 1][2] * q for t, q in relics_dict.items())
            valor_usado = sum(relics_params[t - 1][3] * q for t, q in relics_dict.items())

            caixas.append({
                "number": j + 1, "type": bt,
                "weight_cap": info["weight_cap"],
                "volume_cap": info["volume_cap"],
                "cost": info["cost"],
                "weight_used": peso_usado, "volume_used": volume_usado,
                "value_used": valor_usado, "relics": relics_dict,
            })

        total_cost = sum(box_type_info[col_box_type[j]]["cost"]
                         for j in range(n_cols) if y_sol[j] > 0)
        valid, violations = validate_solution(caixas, relics_params, total_cost, c_max)
        num_boxes = sum(1 for j in range(n_cols) if y_sol[j] > 0)

        accept = False
        if valid:
            if not best.get("valido", False):
                accept = True
            elif num_boxes < best_num_boxes:
                accept = True

        if accept:
            best = {
                "boxes": caixas,
                "num_caixas": num_boxes,
                "custo_total": total_cost,
                "valido": valid,
                "violacoes": violations,
            }
            best_num_boxes = num_boxes
            no_improve_count = 0
            scip_improved = True
            if reduction_factor > 0 and initial_num_boxes > 0:
                if num_boxes <= reduction_factor * initial_num_boxes:
                    break
        else:
            no_improve_count += 1

        M_prev = x_sol
        b_prev = y_sol

        # Encolher k após a solução ficar válida (polimento local)
        if valid and k > k_frac * total_relics:
            k = max(1.0, float(k_frac * total_relics))

        if no_improve_count >= 2:
            break

    elapsed = time.time() - start

    boxes_out = best.get("boxes")
    if boxes_out is not None:
        # Se o SCIP não encontrou nenhuma solução em nenhuma iteração,
        # devolvemos a solução gulosa com status TIME_LIMIT (não FEASIBLE,
        # que daria a entender que o solver encontrou algo viável).
        if not scip_improved and not best.get("valido", False):
            return build_result(boxes_out, best_num_boxes,
                                best.get("custo_total", 0.0),
                                best.get("valido", False),
                                best.get("violacoes", []),
                                elapsed,
                                status_when_valid="FEASIBLE",
                                status_when_invalid="TIME_LIMIT")
        return build_result(boxes_out, best_num_boxes,
                            best.get("custo_total", 0.0),
                            best.get("valido", False),
                            best.get("violacoes", []),
                            elapsed)

    cu = best.get("caixas_utilizadas", [])
    return {
        "caixas_utilizadas": cu,
        "num_caixas": best_num_boxes,
        "tempo": elapsed,
        "status": "FEASIBLE" if best.get("valido", False) else "TIME_LIMIT",
        "custo_total": best.get("custo_total", 0.0),
        "valido": best.get("valido", False),
        "violacoes": best.get("violacoes", []),
    }
