"""Baseline registry: what exists, what is adapted, what is blocked, with evidence. Render with
``python -m hgcal_lab.baselines.registry [--code-dir PATH]`` (the optional code dir refreshes C0's status)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REGISTRY = Path(__file__).with_name("registry.json")
REQUIRED = ("target", "upstream", "native_stage", "local_implementation", "external_requirements", "status", "deviations", "evidence")


def load(path: str | Path = REGISTRY) -> dict:
    reg = json.loads(Path(path).read_text())
    vocab = set(reg["status_vocabulary"])
    for k, e in reg["entries"].items():
        missing = [f for f in REQUIRED if f not in e]
        if missing:
            raise ValueError(f"registry entry {k} lacks {missing}")
        if e["status"] not in vocab:
            raise ValueError(f"registry entry {k}: unknown status {e['status']}")
    return reg


def refresh(reg: dict, code_dir: str | Path | None = None) -> dict:
    """Update C0's status from the actual presence/digests of the supplied modules."""
    if code_dir is not None:
        from .clueeee_adapter import check
        st = check(code_dir)
        reg["entries"]["C0"]["status"] = "available" if st.available else "blocked_missing_source"
        reg["entries"]["C0"]["adapter_check"] = st.as_dict()
    return reg


def render(reg: dict) -> str:
    lines = ["| ID | target | native stage | status | local implementation | blocked on / needs | deviations |", "|---|---|---|---|---|---|---|"]
    for k, e in reg["entries"].items():
        lines.append(f"| {k} | {e['target']} | {e['native_stage']} | **{e['status']}** | {e['local_implementation'] or '-'} | "
                     f"{'; '.join(e['external_requirements']) or '-'} | {e['deviations']} |")
    lines += ["", "Status vocabulary: " + "; ".join(f"`{k}` = {v}" for k, v in reg["status_vocabulary"].items())]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    reg = refresh(load(), a.code_dir)
    print(json.dumps(reg, indent=2) if a.json else render(reg))
