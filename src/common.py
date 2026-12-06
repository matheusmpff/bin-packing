import numpy as np
import random

import argparse
import functools
import json
import os
import time

from src.solvers.scip import backpack_scip
from src.solvers.gurobi import backpack_gurobi
from src.heuristics.greedy import backpack_greedy, HEURISTICS
from src.heuristics.local_branching import backpack_local_branching
from src.heuristics.local_branching_scip import backpack_local_branching_scip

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


# Default parameter tables (5x5 instance from relatorio.typ / slides.typ)
DEFAULT_RELIC_PARAMS = [
    (4, 4, 2, 1000),
    (4, 6, 3, 1200),
    (4, 1, 1, 24000),
    (4, 10, 5, 18000),
    (4, 15, 4, 30000),
]

DEFAULT_BACKPACK_PARAMS = [
    (5, 20, 25, 120),
    (3, 25, 10, 135),
    (2, 40, 30, 240),
    (6, 30, 15, 180),
    (4, 15, 8, 105),
]


def load_instance(path):
    """Carrega uma instância de arquivo JSON em instances/.

    Retorna (backpacks_array, relics_array, c_max, valor_max_caixa).
    """
    import json as _json

    with open(path, "r", encoding="utf-8") as f:
        inst = _json.load(f)

    backpacks = np.array([
        [b["quantity"], b["weight_cap"], b["volume_cap"], b["cost"]]
        for b in inst["backpacks"]
    ])
    relics = np.array([
        [r["quantity"], r["weight"], r["volume"], r["value"]]
        for r in inst["relics"]
    ])

    c_max = inst.get("c_max", None)
    if c_max is None:
        c_max = float(sum(b["cost"] * b["quantity"] for b in inst["backpacks"]) * 0.6)

    valor_max_caixa = inst.get("valor_max_caixa", 45000)

    return backpacks, relics, c_max, valor_max_caixa


# sed is the seed, for the randomness to be reproducible
# num is the number of backpacks
def create_attr(seed, num, relic_params=None, backpack_params=None):
    random.seed(seed)

    if relic_params is None:
        relic_params = DEFAULT_RELIC_PARAMS
    if backpack_params is None:
        backpack_params = DEFAULT_BACKPACK_PARAMS

    """
    Armazena os dados dos tipos de mochilas.

    Colunas:
    quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    """
    n_box_types = len(backpack_params)
    backpack_quants = split_random(num, n_box_types)
    print(backpack_quants)
    backpacks = np.array([
        [backpack_quants[k], p_cap, v_cap, cost]
        for k, (q, p_cap, v_cap, cost) in enumerate(backpack_params)
    ])

    """
    Armazena os dados dos tipos de Relíquias.

    Colunas:
    quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    """
    n_relic_types = len(relic_params)
    relic_quants = split_random(num, n_relic_types)
    relics = np.array([
        [relic_quants[i], p, v, val]
        for i, (q, p, v, val) in enumerate(relic_params)
    ])

    return (backpacks, relics)


def _write_json(solver_name, n_relics, result):
    """Escreve resultado em arquivo JSON: resultado_<solver>_<n>.json"""
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    # Substitui ':' por '_' para nomes de arquivo válidos (ex: local_branching:scip)
    safe_name = solver_name.replace(":", "_")
    out_path = os.path.join(out_dir, f"resultado_{safe_name}_{n_relics}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)


def _run_solver_n_times(solver_name, solver_fn, backpacks, relics, n_threads=1,
                        n_runs=5, write_json=True, c_max=None):
    """Executa um solver n_runs vezes e retorna a média dos resultados.

    Permite comparação justa entre solvers: cada um é executado o mesmo
    número de vezes e o tempo médio é reportado.

    Parâmetros
    ----------
    c_max : float ou None
        Orçamento da instância (R4), passado para todos os solvers.
    """
    total_relics = int(relics[:, QUANTITY].sum())
    results = []

    for _ in range(n_runs):
        start = time.time()
        if c_max is not None:
            result = solver_fn(backpacks, relics, c_max=c_max)
        else:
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

    # Adiciona métricas específicas do Gurobi/SCIP se presentes
    for key in ("iteracoes_simplex", "gap"):
        if key in best:
            out[key] = best[key]

    if write_json:
        _write_json(solver_name, int(total_relics), out)
    return out


def _run_solver(solver_name, solver_fn, backpacks, relics, n_threads=1,
                n_runs=1, write_json=True, c_max=None):
    """Executa um solver n vezes e escreve JSON de saída."""
    return _run_solver_n_times(solver_name, solver_fn, backpacks, relics,
                               n_threads, n_runs, write_json, c_max)


def main():
    ap = argparse.ArgumentParser()

    ALL_CASES = ["20", "100", "500", "800", "1000"]
    ALL_SOLVERS = ["gurobi", "scip", "greedy",
                   "local_branching:gurobi", "local_branching:scip"]

    ap.add_argument("-t", "--n-threads", type=int, default=1,
                    help="Quantidade de threads usadas para o rodar o solver (gurobi, local_branching:gurobi, local_branching:scip)")

    # test-cases e instance são mutuamente exclusivos
    group = ap.add_mutually_exclusive_group()
    group.add_argument("-c", "--test-cases", nargs="+", choices=ALL_CASES,
                       default=ALL_CASES,
                       help="Tamanhos de instância para testar (padrão: todos)")
    group.add_argument("-i", "--instance", type=str, default=None,
                       help="Caminho para arquivo de instância JSON (sobrepõe -c)")

    ap.add_argument("-s", "--solvers", nargs="+", choices=ALL_SOLVERS,
                    default=["gurobi"])
    ap.add_argument("-e", "--seed", type=int, default=None,
                    help="Semente aleatória para os heurísticos (greedy, local_branching)")
    ap.add_argument("-a", "--heuristic", choices=HEURISTICS, default="best_fit",
                    help="Heurística de ordenação de itens do guloso (e usada pelo local branching)")
    ap.add_argument("-j", "--json", action="store_true",
                    help="Escreve arquivo JSON com os resultados")
    ap.add_argument("-r", "--n-runs", type=int, default=1,
                    help="Número de vezes que cada solver é executado (média reportada)")
    ap.add_argument("--instances-dir", type=str, default="instances",
                    help="Diretório contendo arquivos de instância JSON")

    args = ap.parse_args()

    args.test_cases = [int(x) for x in args.test_cases]

    solver_fn = {
        "gurobi": functools.partial(backpack_gurobi, n_threads=args.n_threads),
        "scip": functools.partial(backpack_scip),
        "greedy": functools.partial(backpack_greedy, seed=args.seed,
                                    heuristic=args.heuristic),
        "local_branching:gurobi": functools.partial(backpack_local_branching,
                                                    seed=args.seed,
                                                    heuristic=args.heuristic,
                                                    n_threads=args.n_threads),
        "local_branching:scip": functools.partial(backpack_local_branching_scip,
                                                  seed=args.seed,
                                                  heuristic=args.heuristic,
                                                  n_threads=args.n_threads),
    }

    if args.instance is not None:
        inst_backpacks, inst_relics, inst_c_max, _ = load_instance(args.instance)

        for x in args.solvers:
            _run_solver(x, solver_fn[x], inst_backpacks, inst_relics,
                        args.n_threads, n_runs=args.n_runs,
                        write_json=args.json, c_max=inst_c_max)
    else:
        # Testa com 20 relíquias (instância fixa, dados estáticos)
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
                _run_solver(x, solver_fn[x], backpacks, relics,
                            args.n_threads, n_runs=args.n_runs, write_json=args.json)

        # Testa com 100, 500, 800, 1000 relíquias (dados gerados por create_attr)
        for i in [100, 500, 800, 1000]:
            if i in args.test_cases:
                backpacks, relics = create_attr(1, i)
                for x in args.solvers:
                    _run_solver(x, solver_fn[x], backpacks, relics,
                                args.n_threads, n_runs=args.n_runs, write_json=args.json)

        # Testa com 100, 500, 800, 1000 relíquias (dados gerados por create_attr)
        for i in [100, 500, 800, 1000]:
            if i in args.test_cases:
                backpacks, relics = create_attr(1, i)
                for x in args.solvers:
                    _run_solver(x, solver_fn[x], backpacks, relics,
                                args.n_threads, n_runs=args.n_runs, write_json=args.json)


if __name__ == "__main__":
    main()
