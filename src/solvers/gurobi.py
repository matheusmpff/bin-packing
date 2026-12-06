import gurobipy as gp
from gurobipy import GRB
import numpy as np

from src.heuristics.util import (
    QUANTITY, WEIGHT, VOLUME, COST,
    VALOR_MAX_CAIXA, C_MAX,
    arrays_to_params, compute_c_max, validate_solution,
    caixas_utilizadas_from_boxes,
)


def backpack_gurobi(backpacks, relics, n_threads=1, c_max=None):
    """Resolução direta (MIP) do problema de empacotamento com Gurobi.

    Modelo GENERAL: funciona para qualquer quantidade de tipos de relíquias e
    tipos de caixas (não hardcoded a 5). Restrições:
      R1: valor por caixa <= VALOR_MAX_CAIXA
      R2: volume por caixa <= capacidade
      R3: peso por caixa <= capacidade
      R4: custo total <= C_MAX
      R5: todas as relíquias alocadas
    Objetivo: minimizar número de caixas.

    Parâmetros
    ----------
    backpacks : np.ndarray, shape (n_types, 4)
    relics : np.ndarray, shape (n_types, 4)
    n_threads : int
    c_max : float ou None
        Orçamento total (R4). Se None, usa a convenção padrão
        (0.6 * custo total de todas as caixas disponíveis).
    """
    total_relics = int(relics[:, QUANTITY].sum())
    if c_max is None:
        c_max = compute_c_max(backpacks, relics)

    model = gp.Model("bin_packing")
    model.Params.TimeLimit = 60
    model.Params.Threads = n_threads
    model.Params.OutputFlag = 0

    relics_params = arrays_to_params(relics)
    backpacks_params = arrays_to_params(backpacks)

    n_relic_types = len(relics_params)
    n_box_types = len(backpacks_params)

    j_limits = [int(bp[QUANTITY]) for bp in backpacks_params]
    backpack_weights = [bp[WEIGHT] for bp in backpacks_params]
    backpack_volumes = [bp[VOLUME] for bp in backpacks_params]
    backpack_costs = [bp[COST] for bp in backpacks_params]

    relic_weights = [rp[WEIGHT] for rp in relics_params]
    relic_volumes = [rp[VOLUME] for rp in relics_params]
    relic_values = [rp[COST] for rp in relics_params]
    relic_quantities = [rp[QUANTITY] for rp in relics_params]

    # m[k][j]: caixa j do tipo k usada
    m = []
    for k in range(n_box_types):
        row = []
        for j in range(j_limits[k]):
            row.append(model.addVar(lb=0, vtype=GRB.BINARY, name=f"m_{j}_{k}"))
        m.append(row)

    # x[i][k][j]: quantidade da relíquia tipo i na caixa j do tipo k
    x = []
    for i in range(n_relic_types):
        xt = []
        for k in range(n_box_types):
            xk = []
            for j in range(j_limits[k]):
                xk.append(model.addVar(lb=0, vtype=GRB.INTEGER,
                                       name=f"x_{i}_{j}_{k}"))
            xt.append(xk)
        x.append(xt)

    # R3: peso
    for k in range(n_box_types):
        for j in range(j_limits[k]):
            model.addConstr(
                gp.quicksum(relic_weights[i] * x[i][k][j]
                            for i in range(n_relic_types))
                <= backpack_weights[k] * m[k][j],
                name=f"r3_weight_{k}_{j}",
            )

    # R2: volume
    for k in range(n_box_types):
        for j in range(j_limits[k]):
            model.addConstr(
                gp.quicksum(relic_volumes[i] * x[i][k][j]
                            for i in range(n_relic_types))
                <= backpack_volumes[k] * m[k][j],
                name=f"r2_volume_{k}_{j}",
            )

    # R5: todas as relíquias alocadas (todos os tipos, não apenas 5)
    for i in range(n_relic_types):
        model.addConstr(
            gp.quicksum(x[i][k][j]
                        for k in range(n_box_types)
                        for j in range(j_limits[k]))
            == relic_quantities[i],
            name=f"r5_relic_{i}",
        )

    # R4: orçamento
    model.addConstr(
        gp.quicksum(backpack_costs[k] * m[k][j]
                    for k in range(n_box_types)
                    for j in range(j_limits[k]))
        <= c_max,
        name="r4_budget",
    )

    # R1: valor dentro da caixa
    for k in range(n_box_types):
        for j in range(j_limits[k]):
            model.addConstr(
                gp.quicksum(relic_values[i] * x[i][k][j]
                            for i in range(n_relic_types))
                <= VALOR_MAX_CAIXA * m[k][j],
                name=f"r1_value_{k}_{j}",
            )

    # Quebra de simetria
    for k in range(n_box_types):
        for j in range(j_limits[k] - 1):
            model.addConstr(m[k][j + 1] <= m[k][j], name=f"sym_{k}_{j}")

    # Objetivo: minimizar número de caixas
    model.setObjective(
        gp.quicksum(m[k][j]
                    for k in range(n_box_types)
                    for j in range(j_limits[k])),
        GRB.MINIMIZE,
    )

    model.optimize()

    resultado = {
        "caixas_utilizadas": [],
        "num_caixas": 0,
        "custo_total": 0.0,
        "tempo": float(model.Runtime),
        "status": str(model.status),
        "valido": False,
        "violacoes": [],
        "iteracoes_simplex": int(model.IterCount),
        "gap": float(model.MIPGap),
    }

    if model.status in (GRB.OPTIMAL, GRB.TIME_LIMIT) and model.SolCount > 0:
        caixas = []
        for k in range(n_box_types):
            for j in range(j_limits[k]):
                if m[k][j].X > 0.5:
                    relics_dict = {}
                    peso_usado = 0.0
                    volume_usado = 0.0
                    valor_usado = 0.0
                    for i in range(n_relic_types):
                        val = x[i][k][j].X
                        if val is not None and val > 0.5:
                            val_i = int(round(val))
                            relics_dict[i + 1] = val_i
                            peso_usado += relic_weights[i] * val_i
                            volume_usado += relic_volumes[i] * val_i
                            valor_usado += relic_values[i] * val_i
                    caixas.append({
                        "number": j + 1,
                        "type": k + 1,
                        "weight_cap": backpack_weights[k],
                        "volume_cap": backpack_volumes[k],
                        "cost": backpack_costs[k],
                        "weight_used": peso_usado,
                        "volume_used": volume_usado,
                        "value_used": valor_usado,
                        "relics": relics_dict,
                    })

        total_cost = sum(backpack_costs[k]
                         for k in range(n_box_types)
                         for j in range(j_limits[k])
                         if m[k][j].X > 0.5)
        num_boxes = len(caixas)
        valid, violations = validate_solution(
            caixas, relics_params, total_cost, c_max)

        resultado["caixas_utilizadas"] = caixas_utilizadas_from_boxes(caixas)
        resultado["num_caixas"] = num_boxes
        resultado["custo_total"] = float(total_cost)
        resultado["valido"] = valid
        resultado["violacoes"] = violations
        if model.status == GRB.OPTIMAL:
            resultado["status"] = "OPTIMAL"
        elif valid:
            resultado["status"] = "FEASIBLE"
        else:
            resultado["status"] = "TIME_LIMIT"

    elif model.status == GRB.INFEASIBLE:
        resultado["status"] = "INFEASIBLE"
        resultado["violacoes"] = ["modelo infactível"]

    return resultado
