import numpy as np
import random

import argparse
import functools

from src.solvers.scip import backpack_scip
from src.solvers.gurobi import backpack_gurobi
#Custo máximo para gastar com mochilas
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
    backpacks =np.array( [
        [backpack_quants[0],20,25,120],
        [backpack_quants[1],25,10,135],
        [backpack_quants[2],40,30,240],
        [backpack_quants[3],30,15,180],
        [backpack_quants[4],15,8,105]
    ])

    """
    Armazena os dados dos 5 tipos de Relíquias.

    Colunas:
    quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    """
    relic_quants = split_random(num, 5)
    relics = np.array([
        [relic_quants[0],4,2,1000],
        [relic_quants[1],6,3,1200],
        [relic_quants[2],1,1,24000],
        [relic_quants[3],10,5,18000],
        [relic_quants[4],15,4,30000]
    ])

    return (backpacks, relics)


def main():
    ap = argparse.ArgumentParser()

    ALL_CASES = ["20", "100", "500", "800", "1000"]
    ALL_SOLVERS = ["gurobi", "scip", "greedy", "local_branching"]

    ap.add_argument("-t", "--n-threads", type=int, default=1, help="Number of threads used to run the Gurobi solver")
    ap.add_argument("-c", "--test-cases", nargs="+", choices=ALL_CASES, default=ALL_CASES)
    ap.add_argument("-s", "--solvers", nargs="+", choices=ALL_SOLVERS, default=["gurobi"])

    args = ap.parse_args()

    args.test_cases = [int(x) for x in args.test_cases]
    
    # Armazena os dados dos 5 tipos de mochilas.
    #
    # Colunas:
    # quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    backpacks =np.array( [
        [5,20,25,120],
        [3,25,10,135],
        [2,40,30,240],
        [6,30,15,180],
        [4,15,8,105]
    ])

    # Armazena os dados dos 5 tipos de Relíquias.
    # 
    # Colunas:
    # quantidade | Peso Máx (Kg) | Volume Max (L) | Preço (R$)
    relics = np.array([
        [4,4,2,1000],
        [4,6,3,1200],
        [4,1,1,24000],
        [4,10,5,18000],
        [4,15,4,30000]
    ])

    solver_fn = {
        "gurobi": functools.partial(backpack_gurobi, n_threads=args.n_threads),
        "scip": backpack_scip,
        # XXX: ...
    }

    if 20 in args.test_cases:
        for x in args.solvers:
            solver_fn[x](backpacks, relics)

    for i in [100, 500, 800, 1000]:
        # Essa função é chamada incondicionalmente para não alterar o resultado
        # da geração de números aleatórias em relação à versão anterior do script
        backpacks, relics = create_attr(1, i)

        if i in args.test_cases:
            for x in args.solvers:
                solver_fn[x](backpacks, relics)


if __name__ == "__main__":
    main()
