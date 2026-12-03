import numpy as np
import random

import argparse
import functools
import json
import os
import time

from src.solvers.scip import backpack_scip
from src.solvers.gurobi import backpack_gurobi
from src.heuristics.greedy import backpack_greedy
from src.heuristics.local_branching import backpack_local_branching

# Custo máximo para gastar com mochilas
C_MAX = 1100

# Colunas das mochilas
QUANTITY = 0
WEIGHT = 1
VOLUME = 2
COST = 3


def split_random(limit, n_elements):
    """
    Gera um vetor de inteiros aleatórios com `n_elements` elementos,
    de modo que a soma dos elementos seja igual a `limit`.
    """

    if n_elements == 1:
        return [limit]

    rand_num = random.randrange(n_elements, limit - n_elements)
    print(rand_num)

    if n_elements == 2:
        return [rand_num, limit - rand_num]

    else:
        first = split_random(rand_num, n_elements // 2)
        print(first)
        last = split_random(limit - rand_num, n_elements // 2 + n_elements % 2)
        print(last)

        return first + last


# sed is the seed, for the randomness to be reproducible
# num is the number of backpacks
def create_attr(seed, num):
    random.seed(seed)

    """
    Armazena os dados dos 5 tipos de mochilas.

    Colunas:
    quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    """
    backpack_quants = split_random(num, 5)
    print(backpack_quants)
    backpacks = np.array([
        [backpack_quants[0], 20, 25, 120],
        [backpack_quants[1], 25, 10, 135],
        [backpack_quants[2], 40, 30, 240],
        [backpack_quants[3], 30, 15, 180],
        [backpack_quants[4], 15, 8, 105]
    ])

    """
    Armazena os dados dos 5 tipos de Relíquias.

    Colunas:
    quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    """
    relic_quants = split_random(num, 5)
    relics = np.array([
        [relic_quants[0], 4, 2, 1000],
        [relic_quants[1], 6, 3, 1200],
        [relic_quants[2], 1, 1, 24000],
        [relic_quants[3], 10, 5, 18000],
        [relic_quants[4], 15, 4, 30000]
    ])

    return (backpacks, relics)


def _write_json(solver_name, n_relics, result):
    """Escreve resultado em arquivo JSON: resultado_<solver>_<n>.json"""
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"resultado_{solver_name}_{n_relics}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)


def _run_solver_n_times(solver_name, solver_fn, backpacks, relics, n_threads=1, n_runs=5, write_json=True):
    """Executa um solver n_runs vezes e retorna a média dos resultados.

    Permite comparação justa entre solvers: cada um é executado o mesmo
    número de vezes e o tempo médio é reportado.
    """
    total_relics = int(relics[:, QUANTITY].sum())
    results = []

    for _ in range(n_runs):
        start = time.time()
        result = solver_fn(backpacks, relics)
        elapsed = time.time() - start

        if result is None:
            result = {
                "num_caixas": 0,
                "custo_total": 0.0,
                "tempo": elapsed,
                "status": "ERROR",
                "valido": False,
                "violacoes": ["solver returned None"],
                "caixas_utilizadas": [],
            }

        results.append({
            "num_caixas": int(result.get("num_caixas", 0)),
            "custo_total": float(result.get("custo_total", 0.0)),
            "tempo": float(result.get("tempo", elapsed)),
            "status": str(result.get("status", "UNKNOWN")),
            "valido": bool(result.get("valido", False)),
            "violacoes": result.get("violacoes", []),
            "caixas_utilizadas": result.get("caixas_utilizadas", []),
            "wall_time": elapsed,
        })

    # Agrega resultados: usa a melhor solução válida (menos caixas),
    # ou se nenhuma for válida, a melhor por número de caixas.
    valid_results = [r for r in results if r["valido"]]
    if valid_results:
        best = min(valid_results, key=lambda r: r["num_caixas"])
    else:
        best = min(results, key=lambda r: r["num_caixas"])
    avg_tempo = sum(r["tempo"] for r in results) / len(results)
    avg_wall = sum(r["wall_time"] for r in results) / len(results)

    out = {
        "solver": solver_name,
        "n_relics": int(total_relics),
        "num_caixas": best["num_caixas"],
        "custo_total": best["custo_total"],
        "tempo": avg_tempo,
        "wall_time": avg_wall,
        "status": best["status"],
        "valido": best["valido"],
        "violacoes": best["violacoes"],
        "caixas_utilizadas": best["caixas_utilizadas"],
        "n_runs": n_runs,
    }

    # Adiciona metricas especificas do Gurobi/SCIP se presentes
    for key in ("iteracoes_simplex", "gap"):
        if key in best:
            out[key] = best[key]

    if write_json:
        _write_json(solver_name, int(total_relics), out)
    return out


def _run_solver(solver_name, solver_fn, backpacks, relics, n_threads=1, n_runs=5, write_json=True):
    """Executa um solver n vezes e escreve JSON de saída."""
    return _run_solver_n_times(solver_name, solver_fn, backpacks, relics, n_threads, n_runs, write_json)


def main():
    ap = argparse.ArgumentParser()

    ALL_CASES = ["20", "100", "500", "800", "1000"]
    ALL_SOLVERS = ["gurobi", "scip", "greedy", "local_branching"]

    ap.add_argument("-t", "--n-threads", type=int, default=1,
                    help="Number of threads used to run the Gurobi solver")
    ap.add_argument("-c", "--test-cases", nargs="+", choices=ALL_CASES,
                    default=ALL_CASES)
    ap.add_argument("-s", "--solvers", nargs="+", choices=ALL_SOLVERS,
                    default=["gurobi"])
    ap.add_argument("-j", "--json", action="store_true",
                    help="Escreve arquivo JSON com os resultados")

    args = ap.parse_args()

    args.test_cases = [int(x) for x in args.test_cases]

    solver_fn = {
        "gurobi": functools.partial(backpack_gurobi, n_threads=args.n_threads),
        "scip": backpack_scip,
        "greedy": backpack_greedy,
        "local_branching": backpack_local_branching,
    }

    # Testa com 20 relíquias (instancia fixa, dados estaticos)
    backpacks = np.array([
        [5, 20, 25, 120],
        [3, 25, 10, 135],
        [2, 40, 30, 240],
        [6, 30, 15, 180],
        [4, 15, 8, 105]
    ])
    relics = np.array([
        [4, 4, 2, 1000],
        [4, 6, 3, 1200],
        [4, 1, 1, 24000],
        [4, 10, 5, 18000],
        [4, 15, 4, 30000]
    ])

    if 20 in args.test_cases:
        for x in args.solvers:
            _run_solver(x, solver_fn[x], backpacks, relics, args.n_threads, write_json=args.json)

    # Testa com 100, 500, 800, 1000 relíquias (dados gerados por create_attr)
    for i in [100, 500, 800, 1000]:
        # Essa função é chamada incondicionalmente para não alterar o resultado
        # da geração de números aleatórias em relação à versão anterior do script
        backpacks, relics = create_attr(1, i)

        if i in args.test_cases:
            for x in args.solvers:
                _run_solver(x, solver_fn[x], backpacks, relics, args.n_threads, write_json=args.json)


if __name__ == "__main__":
    main()
