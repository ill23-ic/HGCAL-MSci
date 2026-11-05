"""Common evaluator and comparison report over aligned prediction stores.

Every store is checked to cover the same events with identical evaluated LC indices before any number
is tabulated (``check_aligned``). Degenerate controls (all-one, singletons, all-unassigned, perfect,
label-shuffle) are computed from the truth copies in the stores and reported next to the methods so a
"good" F1 obtained by near-total merging is visible as such. Uncertainties are event bootstraps
(events are the independent unit; pairs within an event are correlated). Training-seed variation is
NOT covered by this bootstrap and must be reported separately.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "hgcal_eval"))
from hgcal_eval.metrics import evaluate_event  # noqa: E402

from .predictions import PredictionStore, check_aligned, degenerate_controls, shuffled_labels  # noqa: E402

METRICS = ("ari", "pair_f1", "pair_precision", "pair_recall", "n_truth_groups", "n_pred_groups", "merge_rate",
           "split_rate", "noise_fraction", "energy_completeness", "energy_contamination")


def event_rows(store: PredictionStore) -> list[dict]:
    rows = []
    for rec in store:
        if rec.labels is None:
            raise ValueError(f"{store.dir}: store has no predicted labels (embeddings only); replay a readout first")
        row = {"event_key": rec.event_key, "node_count": rec.node_count, "status": rec.evaluation_status}
        if rec.evaluation_status == "ok":
            row.update(evaluate_event(rec.truth_labels, rec.labels, rec.energy))
        else:
            row.update({k: float("nan") for k in METRICS})
        rows.append(row)
    return rows


def macro(rows: list[dict]) -> dict[str, float]:
    out = {}
    for k in METRICS:
        vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
        out[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    out["n_events"] = len(rows)
    out["n_failed"] = sum(r["status"] != "ok" for r in rows)
    return out


def bootstrap_mean(values, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_difference(rows_a: list[dict], rows_b: list[dict], key: str = "ari", n_boot: int = 1000, seed: int = 0):
    """Bootstrap over events of mean(metric_b - metric_a) using the shared event order."""
    a = np.array([r[key] for r in rows_a], dtype=float)
    b = np.array([r[key] for r in rows_b], dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return bootstrap_mean(b[m] - a[m], n_boot=n_boot, seed=seed)


def controls_rows(store: PredictionStore) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for rec in store:
        ctrl = degenerate_controls(rec.truth_labels)
        ctrl["label_shuffle"] = shuffled_labels(rec.truth_labels, seed=abs(hash_stable(rec.event_key)) % (2**31))
        for name, lab in ctrl.items():
            out.setdefault(name, []).append({"event_key": rec.event_key, "status": "ok", "node_count": rec.node_count,
                                             **evaluate_event(rec.truth_labels, lab, rec.energy)})
    return out


def hash_stable(s: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "little")


def _fmt(v) -> str:
    if isinstance(v, float):
        return "nan" if not np.isfinite(v) else (f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}")
    return str(v)


def compare_report(stores: dict[str, PredictionStore], out_dir: str | Path, *, title: str, data_source: str,
                   reference: str | None = None, n_boot: int = 1000) -> dict:
    """Write report.md + report.json. ``data_source`` must say what the inputs are (e.g. SYNTHETIC fixture)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    align = check_aligned(stores)
    names = list(stores)
    reference = reference or names[0]
    rows = {n: event_rows(s) for n, s in stores.items()}
    order = [r["event_key"] for r in rows[reference]]
    for n in names:  # same event order for paired statistics
        by_key = {r["event_key"]: r for r in rows[n]}
        rows[n] = [by_key[k] for k in order]
    summary = {n: macro(r) for n, r in rows.items()}
    ctrl_rows = controls_rows(stores[reference])
    ctrl_summary = {n: macro(r) for n, r in ctrl_rows.items()}
    boot = {n: {k: bootstrap_mean([r[k] for r in rows[n]], n_boot=n_boot, seed=1) for k in ("ari", "pair_f1")} for n in names}
    diffs = {n: {k: paired_difference(rows[reference], rows[n], k, n_boot=n_boot, seed=2) for k in ("ari", "pair_f1")}
             for n in names if n != reference}
    nodes = [r["node_count"] for r in rows[reference]]
    sources = {n: s.index["data_source"] for n, s in stores.items()}

    lines = [f"# {title}", "", f"**Data source: {data_source}.** Stores declare: {json.dumps(sources)}.", "",
             f"Events compared: {align['n_events']} (identical event keys and evaluated LC indices in every store; "
             f"checked before tabulating). Nodes per event: min {min(nodes)}, median {int(np.median(nodes))}, max {max(nodes)}.",
             "", "## Provenance", "", "| store | model_id | objective | readout | readout params | checkpoint sha256 | selection manifest | failed |",
             "|---|---|---|---|---|---|---|---|"]
    for n, s in stores.items():
        i = s.index
        lines.append(f"| {n} | {i['model_id']} | {i['objective_id']} | {i['readout_id']} | `{json.dumps(i['readout_parameters'])}` | "
                     f"{(i['checkpoint_sha256'] or '-')[:12]} | {(i['selection_manifest_digest'] or '-')[:12]} | {summary[n]['n_failed']} |")
    lines += ["", "## Metrics (macro mean over events)", "", "| store | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(_fmt(summary[n][k]) for k in METRICS) + " |")
    lines += ["", "## Degenerate controls (from truth; not methods)", "", "| control | " + " | ".join(METRICS) + " |",
              "|---|" + "---:|" * len(METRICS)]
    for n in ctrl_summary:
        lines.append(f"| {n} | " + " | ".join(_fmt(ctrl_summary[n][k]) for k in METRICS) + " |")
    lines += ["", f"## Event-bootstrap 95% intervals (n_boot={n_boot}; training-seed variation NOT included)", "",
              "| store | ARI mean [2.5%, 97.5%] | pair F1 mean [2.5%, 97.5%] | ΔARI vs " + reference + " | Δpair F1 vs " + reference + " |",
              "|---|---|---|---|---|"]
    for n in names:
        a, f = boot[n]["ari"], boot[n]["pair_f1"]
        if n == reference:
            d = "reference | reference"
        else:
            da, df = diffs[n]["ari"], diffs[n]["pair_f1"]
            d = f"{da[0]:+.4f} [{da[1]:+.4f}, {da[2]:+.4f}] | {df[0]:+.4f} [{df[1]:+.4f}, {df[2]:+.4f}]"
        lines.append(f"| {n} | {a[0]:.4f} [{a[1]:.4f}, {a[2]:.4f}] | {f[0]:.4f} [{f[1]:.4f}, {f[2]:.4f}] | {d} |")
    conv = stores[reference].index["conventions"]
    lines += ["", "## Conventions", ""] + [f"- **{k}**: {v}" for k, v in conv.items()]
    lines += ["", "## Reading guide", "",
              "- `all_one_cluster` shows the pair recall/F1 obtainable by merging everything; a method near it has not separated showers.",
              "- `singletons` and `all_unassigned` show the floor; note ARI and pair metrics treat `-1` differently (see conventions).",
              "- `perfect` is the ceiling under whole-LC assignment with the stored truth; `label_shuffle` is the chance level for the true group sizes.",
              "- Energy metrics are dominant-label proxies on sampled LC inputs, not CMS association scores.", ""]
    (out_dir / "report.md").write_text("\n".join(lines))
    payload = {"title": title, "data_source": data_source, "alignment": align, "summary": summary, "controls": ctrl_summary,
               "bootstrap": boot, "paired_differences_vs_reference": diffs, "reference": reference,
               "per_event": {n: rows[n] for n in names}}
    (out_dir / "report.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload
