"""Utilitarios compartilhados entre os heurísticos (greedy e local branching).

Evita duplicacao de codigo entre src/heuristics/greedy.py e
src/heuristics/local_branching.py.
"""

import numpy as np

# Colunas das mochilas (alinhado com src/common.py e src/solvers/gurobi.py)
QUANTITY = 0
WEIGHT = 1
VOLUME = 2
COST = 3

# Restricao R1: valor maximo de relíquias permitido em uma única caixa
VALOR_MAX_CAIXA = 45000

# Orcamento default para aquisicao de caixas (R4); igual ao de gurobi.py
C_MAX = 1100


def arrays_to_params(arr):
    """Converte um array numpy (n,4) com colunas QUANTITY, WEIGHT, VOLUME, COST
    numa lista de tuplas (qty, peso/weight_cap, volume/volume_cap, valor/custo)."""
    params = []
    for row in arr:
        params.append((int(row[QUANTITY]), float(row[WEIGHT]), float(row[VOLUME]), float(row[COST])))
    return params


def compute_c_max(backpacks, relics):
    """Orcamento (R4): mesma convencao de gurobi.py."""
    total_relics = int(relics[:, QUANTITY].sum())
    if total_relics == 20:
        return C_MAX
    return float((backpacks[:, COST] * backpacks[:, QUANTITY]).sum() * 0.6)


def validate_solution(boxes, relics_params, total_cost, c_max, valor_max_caixa=VALOR_MAX_CAIXA):
    """Verifica R1..R5. Retorna (valido, lista_de_violacoes).

    `boxes` e uma lista de dicionarios com chaves:
    number, type, weight_cap, volume_cap, cost, weight_used, volume_used,
    value_used, relics (dict tipo->qtd).
    """
    violations = []
    for box in boxes:
        if box["value_used"] > valor_max_caixa:
            violations.append(
                "R1: box %s (type %s) value %s > %s"
                % (box["number"], box["type"], box["value_used"], valor_max_caixa)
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

    # R5: todas as relíquias alocadas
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


def caixas_utilizadas_from_boxes(boxes):
    """Converte a representacao interna de caixas para o formato de saida."""
    return [
        {
            "numero": b["number"],
            "tipo": b["type"],
            "reliquias": {str(t): q for t, q in b["relics"].items()},
        }
        for b in boxes
    ]


def build_result(boxes, num_boxes, custo_total, valido, violacoes, elapsed,
                 status_when_valid="OPTIMAL", status_when_invalid="FEASIBLE"):
    """Monta o dicionario de resultado padronizado para os heurísticos."""
    return {
        "caixas_utilizadas": caixas_utilizadas_from_boxes(boxes),
        "num_caixas": int(num_boxes),
        "tempo": float(elapsed),
        "status": status_when_valid if valido else status_when_invalid,
        "custo_total": float(custo_total),
        "valido": bool(valido),
        "violacoes": list(violacoes),
    }
