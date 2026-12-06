import random
import time

import numpy as np

from src.heuristics.util import (
    QUANTITY, WEIGHT, VOLUME, COST,
    VALOR_MAX_CAIXA, C_MAX,
    arrays_to_params, compute_c_max, validate_solution,
    caixas_utilizadas_from_boxes, build_result,
)

# Heurísticas disponíveis para ordenação/seleção de itens
HEURISTICS = ("best_fit", "value", "size", "density", "random")

DEFAULT_MIN_RESTARTS = 3
DEFAULT_MAX_RESTARTS = 20
DEFAULT_MIN_VALID_RUNS = 1


def _item_sort_key(item, heuristic, rng):
    """Chave de ordenação para os itens (relíquias individuais) conforme heurística."""
    w, vol, val = item["weight"], item["volume"], item["value"]
    if heuristic == "value":
        return -val
    if heuristic == "size":
        return -(w + vol)
    if heuristic == "density":
        return -(val / max(w, 1e-9))
    if heuristic == "random":
        return rng.random()
    # best_fit: itens mais restritivos primeiro (alto valor e tamanho)
    return -(val + 100.0 * (w + vol))


def _box_fit_score(box, item):
    """Best-fit multidimensional.

    Retorna a maior fração de utilização (peso, volume, valor) após colocar o
    item na caixa. Quanto menor, melhor (caixa mais aproveitada).
    Retorna None se o item não couber.
    """
    new_w = box["weight_used"] + item["weight"]
    new_vol = box["volume_used"] + item["volume"]
    new_val = box["value_used"] + item["value"]

    if (new_w > box["weight_cap"] or new_vol > box["volume_cap"]
            or new_val > VALOR_MAX_CAIXA):
        return None

    uw = new_w / box["weight_cap"]
    uvol = new_vol / box["volume_cap"]
    uval = new_val / VALOR_MAX_CAIXA
    return max(uw, uvol, uval)


def backpack_greedy(backpacks, relics, seed=None, heuristic="best_fit",
                    min_restarts=DEFAULT_MIN_RESTARTS, max_restarts=DEFAULT_MAX_RESTARTS,
                    min_valid_runs=DEFAULT_MIN_VALID_RUNS, time_limit=None,
                    c_max=None):
    """Heurística construtiva para empacotamento de caixas (bin packing).

    Estrutura:
      1. Expande relíquias em itens individuais e os ordena pela heurística
         escolhida (itens mais restritivos primeiro).
      2. Para cada item, tenta colocá-lo numa caixa já aberta de forma
         probabilística (best-fit suavizado: caixas mais aproveitadas são mais
         prováveis, mas qualquer caixa viável pode ser escolhida).
      3. Se nenhuma caixa aberta comportar o item, abre uma nova caixa do tipo
         que melhor o acomoda (escolha probabilística entre os tipos viáveis),
         respeitando o orçamento R4.
      4. Repete com reinicializações aleatórias; retorna a melhor solução
         valida (menos caixas) encontrada.

    Parâmetros
    ----------
    backpacks : np.ndarray, shape (n_types, 4)
        Colunas: QUANTITY, WEIGHT, VOLUME, COST por tipo de caixa.
    relics : np.ndarray, shape (n_types, 4)
        Colunas: QUANTITY, WEIGHT, VOLUME, COST (valor) por tipo de relíquia.
    seed : int ou None
        Semente para reprodutibilidade.
    heuristic : str
        Heurística de ordenação de itens (ver HEURISTICS).
    min_restarts / max_restarts / min_valid_runs : int
        Controle de reinicializações da heurística gulosa. Reinicializações
        diversificam a solução, evitando que uma seed ruim estrague o resultado.
    time_limit : float ou None
        Limite de tempo (s) para a heurística.
    c_max : float ou None
        Orçamento total (R4). Se None, usa a convenção padrão
        (0.6 * custo total de todas as caixas disponíveis).
    """
    if heuristic not in HEURISTICS:
        raise ValueError(f"heurística desconhecida '{heuristic}'. Use uma de {HEURISTICS}")

    start = time.time()

    relics_params = arrays_to_params(relics)
    backpacks_params = arrays_to_params(backpacks)
    if c_max is None:
        c_max = compute_c_max(backpacks, relics)

    # Expande relíquias em itens individuais: (tipo, peso, volume, valor)
    base_items = []
    for t_idx, (qty, w, vol, val) in enumerate(relics_params, start=1):
        for _ in range(qty):
            base_items.append({"type": t_idx, "weight": w, "volume": vol, "value": val})

    n_types_box = len(backpacks_params)
    box_info = {k: (backpacks_params[k - 1][WEIGHT], backpacks_params[k - 1][VOLUME],
                    backpacks_params[k - 1][COST])
                for k in range(1, n_types_box + 1)}

    rng = random.Random(seed)

    best = None
    valid_count = 0

    restart = 0
    while restart < max_restarts:
        restart += 1

        if time_limit is not None and (time.time() - start) > time_limit:
            break

        # Nova ordem de itens a cada restart (aleatoriedade controlada)
        items = list(base_items)
        items.sort(key=lambda it: (_item_sort_key(it, heuristic, rng)
                                   + rng.random() * 1e-6,
                                   rng.random()))

        # Caixas disponíveis por tipo (quantidade restante)
        boxes_remaining = {k: backpacks_params[k - 1][QUANTITY] for k in range(1, n_types_box + 1)}

        boxes = []
        cost_accumulated = 0.0

        def open_box_for_item(item):
            nonlocal cost_accumulated
            candidates = []
            scores = []
            for k in range(1, n_types_box + 1):
                if boxes_remaining.get(k, 0) <= 0:
                    continue
                w_cap, v_cap, cost = box_info[k]
                if cost_accumulated + cost > c_max + 1e-9:
                    continue
                if (item["weight"] > w_cap or item["volume"] > v_cap
                        or item["value"] > VALOR_MAX_CAIXA):
                    continue
                s = max(item["weight"] / w_cap, item["volume"] / v_cap,
                        item["value"] / VALOR_MAX_CAIXA)
                candidates.append(k)
                scores.append(s)
            if not candidates:
                return None
            # Escolhe probabilistamente: melhor ajustamento e menor custo
            # são mais prováveis, mas qualquer tipo viável pode ser escolhido.
            weights = [1.0 / (s + 1e-6) for s in scores]
            best_k = rng.choices(candidates, weights=weights, k=1)[0]
            w_cap, v_cap, cost = box_info[best_k]
            boxes_remaining[best_k] -= 1
            cost_accumulated += cost
            box = {
                "number": len(boxes) + 1,
                "type": best_k,
                "weight_cap": w_cap,
                "volume_cap": v_cap,
                "cost": cost,
                "weight_used": 0,
                "volume_used": 0,
                "value_used": 0,
                "relics": {},
            }
            boxes.append(box)
            return box

        for item in items:
            # Escolhe onde colocar o item de forma probabilistica (best-fit suavizado).
            feasible = []
            scores = []
            for b in boxes:
                s = _box_fit_score(b, item)
                if s is not None:
                    feasible.append(b)
                    scores.append(s)
            if feasible:
                weights = [1.0 / (s + 1e-6) for s in scores]
                best_box = rng.choices(feasible, weights=weights, k=1)[0]
            else:
                best_box = None

            if best_box is not None:
                best_box["weight_used"] += item["weight"]
                best_box["volume_used"] += item["volume"]
                best_box["value_used"] += item["value"]
                best_box["relics"][item["type"]] = best_box["relics"].get(item["type"], 0) + 1
            else:
                new_box = open_box_for_item(item)
                if new_box is None:
                    # Não foi possível colocar o item: falha deste restart
                    break
                new_box["weight_used"] += item["weight"]
                new_box["volume_used"] += item["volume"]
                new_box["value_used"] += item["value"]
                new_box["relics"][item["type"]] = new_box["relics"].get(item["type"], 0) + 1

        total_cost = sum(b["cost"] for b in boxes)
        valid, violations = validate_solution(boxes, relics_params, total_cost, c_max)
        num_boxes = len(boxes)

        # Número de relíquias colocadas (para ranquear soluções inválidas)
        placed_total = sum(sum(b["relics"].values()) for b in boxes)

        candidate = {
            "boxes": boxes,
            "num_caixas": num_boxes,
            "custo_total": total_cost,
            "valido": valid,
            "violacoes": violations,
            "placed_total": placed_total,
        }

        if valid:
            valid_count += 1
            if best is None or num_boxes < best["num_caixas"]:
                best = candidate
            if valid_count >= min_valid_runs and restart >= min_restarts:
                break
        else:
            # Guarda a melhor inválida apenas se ainda não tivermos nenhuma válida
            if best is None or (not best["valido"] and placed_total > best.get("placed_total", -1)):
                best = candidate

        if restart >= min_restarts and valid_count >= min_valid_runs:
            break

    elapsed = time.time() - start

    if best is None:
        return build_result([], 0, 0.0, False, ["feasible solution not found"], elapsed,
                            status_when_valid="FEASIBLE", status_when_invalid="INFEASIBLE")

    return build_result(best["boxes"], best["num_caixas"], best["custo_total"],
                        best["valido"], best["violacoes"], elapsed)
