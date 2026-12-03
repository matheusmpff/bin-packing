#!/usr/bin/env python3

"""Instance generator for the bin-packing problem.

Generates JSON instance files under the instances/ directory. Each instance
defines the relic types and box types used by the solvers.

Instance format (JSON):
{
    "name": "instance_name",
    "description": "human-readable description",
    "backpacks": [
        {"quantity": 5, "weight_cap": 20, "volume_cap": 25, "cost": 120},
        ...
    ],
    "relics": [
        {"quantity": 4, "weight": 4, "volume": 2, "value": 1000},
        ...
    ],
    "c_max": 1100,
    "valor_max_caixa": 45000
}
"""

import json
import os
import random
import sys


# ---------------------------------------------------------------------------
# Base instance – the static instance currently hard-coded in src/common.py
# ---------------------------------------------------------------------------
BASE_INSTANCE = {
    "name": "base",
    "description": "Original 5x5 instance from relatorio.typ / slides.typ",
    "backpacks": [
        {"quantity": 5, "weight_cap": 20, "volume_cap": 25, "cost": 120},
        {"quantity": 3, "weight_cap": 25, "volume_cap": 10, "cost": 135},
        {"quantity": 2, "weight_cap": 40, "volume_cap": 30, "cost": 240},
        {"quantity": 6, "weight_cap": 30, "volume_cap": 15, "cost": 180},
        {"quantity": 4, "weight_cap": 15, "volume_cap": 8,  "cost": 105},
    ],
    "relics": [
        {"quantity": 4, "weight": 4,  "volume": 2,  "value": 1000},
        {"quantity": 4, "weight": 6,  "volume": 3,  "value": 1200},
        {"quantity": 4, "weight": 1,  "volume": 1,  "value": 24000},
        {"quantity": 4, "weight": 10, "volume": 5,  "value": 18000},
        {"quantity": 4, "weight": 15, "volume": 4,  "value": 30000},
    ],
    "c_max": 1100,
    "valor_max_caixa": 45000,
}


# ---------------------------------------------------------------------------
# Bigger instances – more types, larger quantities, larger values
# ---------------------------------------------------------------------------

def _random_instance(seed, n_relic_types, n_box_types, qty_scale=1.0):
    """Generate a random instance with the given numbers of types."""
    rng = random.Random(seed)

    backpacks = []
    for k in range(n_box_types):
        backpacks.append({
            "quantity": int(rng.randint(3, 10) * qty_scale),
            "weight_cap": rng.randint(15, 50),
            "volume_cap": rng.randint(10, 40),
            "cost": rng.randint(80, 250),
        })

    relics = []
    for i in range(n_relic_types):
        relics.append({
            "quantity": int(rng.randint(2, 8) * qty_scale),
            "weight": rng.randint(1, 20),
            "volume": rng.randint(1, 15),
            "value": rng.randint(500, 35000),
        })

    return {
        "backpacks": backpacks,
        "relics": relics,
        "c_max": sum(b["cost"] * b["quantity"] for b in backpacks) * 0.6,
        "valor_max_caixa": 45000,
    }


def generate_all(output_dir="instances"):
    """Write all instance files to output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    instances = []

    # Base instance (static, from common.py)
    instances.append(BASE_INSTANCE)

    # Bigger instances
    bigger_specs = [
        ("small",   8,  6, 1.0, 42),
        ("medium",  12, 8, 2.0, 43),
        ("large",   20, 12, 4.0, 44),
        ("xlarge",  40, 20, 8.0, 45),
    ]

    for name, n_rel, n_box, scale, seed in bigger_specs:
        inst = _random_instance(seed, n_rel, n_box, qty_scale=scale)
        inst["name"] = name
        inst["description"] = (
            f"{n_rel} relic types, {n_box} box types, "
            f"~{scale}x quantity scale (seed={seed})"
        )
        instances.append(inst)

    for inst in instances:
        path = os.path.join(output_dir, f"{inst['name']}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(inst, f, indent=2, ensure_ascii=False)
        print(f"Wrote {path} ({len(inst['relics'])} relic types, "
              f"{len(inst['backpacks'])} box types)")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "instances"
    generate_all(out)
