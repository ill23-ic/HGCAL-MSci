#!/usr/bin/env python3
"""Generate the controlled CLUEEEE experiment configurations from an EXTERNAL original config.json.

Reads the original (never modified), checks the three factor keys exist, and writes one config per cell
changing ONLY those keys. Nothing else in the config is touched, so every other setting (architecture,
CLUE parameters, lambda_noise, seed, epochs, ...) stays identical to the original.

  ID     contrastive_mode  lambda_clue  learnable_clue  question
  C-P1   provided          1.0          false           historical joint objective (replay/control)
  C-K1   khosla            1.0          false           contrastive formulation (vs C-P1)
  C-K0   khosla            0.0          false           joint CLUE training within khosla (vs C-K1)
  C-P0   provided          0.0          false           optional 4th factorial cell (interaction)
  C-K1L  khosla            1.0          true            fixed vs trainable CLUE parameters (vs C-K1)

NOTE on C-K0/C-P0: with the UNMODIFIED supplied modules a zero weight does not skip the soft solve
(earlier audit); runtime is therefore not a contrastive-only benchmark. A genuine bypass needs a patch
to a working copy of ticl_gnn.py (see experiments/ZERO_WEIGHT_BYPASS.md), which this script cannot write
without that source. The manifest records this.

Usage: python experiments/make_configs.py --original local/original/config.json --out local/experiments/controlled
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CELLS = {
    "C-P1": {"contrastive_mode": "provided", "lambda_clue": 1.0, "learnable_clue": False},
    "C-K1": {"contrastive_mode": "khosla", "lambda_clue": 1.0, "learnable_clue": False},
    "C-K0": {"contrastive_mode": "khosla", "lambda_clue": 0.0, "learnable_clue": False},
    "C-P0": {"contrastive_mode": "provided", "lambda_clue": 0.0, "learnable_clue": False},
    "C-K1L": {"contrastive_mode": "khosla", "lambda_clue": 1.0, "learnable_clue": True},
}
FACTORS = ("contrastive_mode", "lambda_clue", "learnable_clue")


def generate(original: Path, out: Path, cells: dict = CELLS) -> dict:
    text = original.read_text()
    cfg = json.loads(text)
    missing = [k for k in FACTORS if k not in cfg]
    if missing:
        raise KeyError(f"{original}: original config lacks factor keys {missing}; refusing to guess")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"original": str(original), "original_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "original_factors": {k: cfg[k] for k in FACTORS}, "cells": {}}
    for cid, factors in cells.items():
        new = dict(cfg); new.update(factors)
        changed = {k: (cfg[k], factors[k]) for k in FACTORS if cfg[k] != factors[k]}
        body = json.dumps(new, indent=2) + "\n"
        path = out / f"config_{cid}.json"
        path.write_text(body)
        manifest["cells"][cid] = {"path": path.name, "sha256": hashlib.sha256(body.encode()).hexdigest(),
                                  "factors": factors, "changed_from_original": {k: {"from": a, "to": b} for k, (a, b) in changed.items()},
                                  "identical_to_original": not changed,
                                  "soft_solve_bypassed": False if factors["lambda_clue"] == 0 else None,
                                  "note": ("lambda_clue=0 does NOT skip the soft solve in unmodified modules" if factors["lambda_clue"] == 0 else "")}
    (out / "controlled_configs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", type=Path, required=True, help="external original config.json (read only)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = generate(a.original.expanduser(), a.out.expanduser())
    for cid, c in m["cells"].items():
        print(cid, c["path"], "changes:", {k: v["to"] for k, v in c["changed_from_original"].items()} or "none (= original)")


if __name__ == "__main__":
    main()
