"""Read prediction exports written by Isaac's HGCAL-MSci runner (example_<sample>.npz)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import evaluate_event

REQUIRED = ("gen_idx", "predicted_labels", "E")


def evaluate_npz(path: str | Path, k: int = 16) -> dict[str, float | str]:
    data = np.load(Path(path), allow_pickle=False)
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise KeyError(f"{path}: missing arrays {missing}")
    out = evaluate_event(
        data["gen_idx"], data["predicted_labels"], energy=data["E"],
        embeddings=data["embeddings"] if "embeddings" in data else None, k=k,
    )
    out["file"] = Path(path).name
    out["n_nodes"] = int(data["gen_idx"].shape[0])
    return out


def evaluate_run_dir(run_dir: str | Path, k: int = 16) -> list[dict[str, float | str]]:
    return [evaluate_npz(p, k=k) for p in sorted(Path(run_dir).glob("example_*.npz"))]


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Evaluate runner example_*.npz exports.")
    parser.add_argument("run_dir")
    parser.add_argument("--k", type=int, default=16)
    args = parser.parse_args(argv)
    rows = evaluate_run_dir(args.run_dir, k=args.k)
    print(json.dumps(rows, indent=2, default=float))


if __name__ == "__main__":
    main()
