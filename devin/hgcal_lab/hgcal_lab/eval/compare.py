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


class ProvenanceError(ValueError):
    pass


PROVENANCE_KEYS = ("checkpoint_sha256", "config", "code_sha256")


def is_synthetic(store: PredictionStore) -> bool:
    return "SYNTHETIC" in str(store.index.get("data_source", "")).upper()


def is_trained(store: PredictionStore) -> bool:
    return str(store.index.get("objective_id", "none")).lower() not in ("none", "geometry", "")


def missing_provenance(store: PredictionStore) -> list[str]:
    """Keys a real trained-model store must carry before its numbers may appear in a report."""
    if is_synthetic(store) or not is_trained(store):
        return []
    prov = store.index.get("provenance") or {}
    return [k for k in PROVENANCE_KEYS if not prov.get(k)]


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


def common_valid_mask(rows: dict[str, list[dict]], key: str | None = None) -> np.ndarray:
    """Events (shared order) with status ok in EVERY store, and, if ``key`` is given, a finite value of
    that metric in every store. All paired statistics use this one mask so every Δ is over the same events."""
    names = list(rows)
    n = len(rows[names[0]])
    m = np.ones(n, dtype=bool)
    for r in rows.values():
        assert len(r) == n
        m &= np.array([x["status"] == "ok" for x in r])
        if key is not None:
            m &= np.isfinite(np.array([x.get(key, np.nan) for x in r], dtype=float))
    return m


def paired_difference(rows_a: list[dict], rows_b: list[dict], key: str = "ari", n_boot: int = 1000, seed: int = 0,
                      mask: np.ndarray | None = None) -> dict:
    """Bootstrap over events of mean(metric_b - metric_a) on the shared event order restricted to ``mask``
    (default: events ok and finite in both). Returns mean, 2.5%, 97.5% and the number of events used."""
    a = np.array([r[key] for r in rows_a], dtype=float)
    b = np.array([r[key] for r in rows_b], dtype=float)
    m = np.isfinite(a) & np.isfinite(b) if mask is None else (np.asarray(mask, bool) & np.isfinite(a) & np.isfinite(b))
    mean, lo, hi = bootstrap_mean(b[m] - a[m], n_boot=n_boot, seed=seed)
    return {"mean": mean, "lo": lo, "hi": hi, "n_events": int(m.sum())}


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
                   reference: str | None = None, n_boot: int = 1000, allow_missing_provenance: bool = False) -> dict:
    """Write report.md + report.json. ``data_source`` must say what the inputs are (e.g. SYNTHETIC fixture).

    Real (non-synthetic) trained-model stores must carry provenance (checkpoint sha256, training config,
    code sha256) or ``ProvenanceError`` is raised; ``allow_missing_provenance=True`` instead stamps the
    report with a MISSING PROVENANCE warning on the affected rows.
    Paired statistics and the main metric table use ONE common mask: events with status ok in every store
    (per metric, additionally finite in every store). Per-store "all valid" macros are reported alongside."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    align = check_aligned(stores)
    names = list(stores)
    reference = reference or names[0]
    missing = {n: missing_provenance(s) for n, s in stores.items()}
    if any(missing.values()) and not allow_missing_provenance:
        raise ProvenanceError("real trained-model stores without provenance: "
                              + "; ".join(f"{n} lacks {m}" for n, m in missing.items() if m)
                              + ". Pass provenance=... to PredictionStore.create or allow_missing_provenance=True to report with a warning.")
    rows = {n: event_rows(s) for n, s in stores.items()}
    order = [r["event_key"] for r in rows[reference]]
    for n in names:  # same event order for paired statistics
        by_key = {r["event_key"]: r for r in rows[n]}
        rows[n] = [by_key[k] for k in order]
    common = common_valid_mask(rows)
    rows_common = {n: [r for r, m in zip(rows[n], common) if m] for n in names}
    summary_all = {n: macro(r) for n, r in rows.items()}
    summary = {n: macro(r) for n, r in rows_common.items()}
    for n in names:
        summary[n]["n_valid_all"] = summary_all[n]["n_events"] - summary_all[n]["n_failed"]
        summary[n]["n_common_valid"] = int(common.sum())
    failed = {n: [(r["event_key"], r["status"]) for r in rows[n] if r["status"] != "ok"] for n in names}
    ctrl_rows = controls_rows(stores[reference])
    ctrl_rows = {c: [r for r, m in zip(rs, common) if m] for c, rs in ctrl_rows.items()}
    ctrl_summary = {n: macro(r) for n, r in ctrl_rows.items()}
    masks = {k: common_valid_mask(rows, k) for k in ("ari", "pair_f1")}
    boot = {n: {k: bootstrap_mean([r[k] for r, m in zip(rows[n], masks[k]) if m], n_boot=n_boot, seed=1) for k in ("ari", "pair_f1")} for n in names}
    diffs = {n: {k: paired_difference(rows[reference], rows[n], k, n_boot=n_boot, seed=2, mask=masks[k]) for k in ("ari", "pair_f1")}
             for n in names if n != reference}
    nodes = [r["node_count"] for r in rows[reference]]
    sources = {n: s.index["data_source"] for n, s in stores.items()}

    lines = [f"# {title}", "", f"**Data source: {data_source}.** Stores declare: {json.dumps(sources)}.", ""]
    if any(missing.values()):
        lines += ["**WARNING: MISSING PROVENANCE** for real trained-model stores: "
                  + "; ".join(f"`{n}` lacks {m}" for n, m in missing.items() if m) + ". Numbers below are not attributable to a checkpoint/config/code state.", ""]
    lines += [f"Events aligned: {align['n_events']} (identical event keys and evaluated LC indices in every store; checked before tabulating). "
              f"Common valid events (status ok in every store): {int(common.sum())}; per-metric masks additionally require a finite value in every store "
              f"(ARI: {int(masks['ari'].sum())}, pair F1: {int(masks['pair_f1'].sum())}). "
              f"Nodes per event: min {min(nodes)}, median {int(np.median(nodes))}, max {max(nodes)}.",
              "", "## Provenance", "", "| store | model_id | objective | readout | readout params | checkpoint sha256 | code sha256 | config | selection manifest | valid / total | failed |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, s in stores.items():
        i = s.index; prov = i.get("provenance") or {}
        lines.append(f"| {n} | {i['model_id']} | {i['objective_id']} | {i['readout_id']} | `{json.dumps(i['readout_parameters'])}` | "
                     f"{(prov.get('checkpoint_sha256') or i.get('checkpoint_sha256') or '-')[:12]} | {(prov.get('code_sha256') or '-')[:12]} | "
                     f"{'yes' if prov.get('config') else '-'} | {(i['selection_manifest_digest'] or '-')[:12]} | "
                     f"{summary[n]['n_valid_all']} / {summary_all[n]['n_events']} | {summary_all[n]['n_failed']} |")
    if any(failed.values()):
        lines += ["", "Failed / undefined events (excluded from every table below):"] + \
                 [f"- `{n}`: " + ", ".join(f"{k} ({st})" for k, st in f) for n, f in failed.items() if f]
    lines += ["", f"## Metrics (macro mean over the {int(common.sum())} common valid events)", "", "| store | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(_fmt(summary[n][k]) for k in METRICS) + " |")
    if any(summary_all[n]["n_failed"] for n in names):
        lines += ["", "Per-store macro over each store's OWN valid events (not comparable across rows):", "", "| store | n_valid | " + " | ".join(METRICS) + " |", "|---|---:|" + "---:|" * len(METRICS)]
        for n in names:
            lines.append(f"| {n} | {summary[n]['n_valid_all']} | " + " | ".join(_fmt(summary_all[n][k]) for k in METRICS) + " |")
    lines += ["", "## Degenerate controls (from truth; not methods)", "", "| control | " + " | ".join(METRICS) + " |",
              "|---|" + "---:|" * len(METRICS)]
    for n in ctrl_summary:
        lines.append(f"| {n} | " + " | ".join(_fmt(ctrl_summary[n][k]) for k in METRICS) + " |")
    lines += ["", f"## Event-bootstrap 95% intervals (n_boot={n_boot}; common finite-event masks; training-seed variation NOT included)", "",
              "| store | ARI mean [2.5%, 97.5%] | pair F1 mean [2.5%, 97.5%] | ΔARI vs " + reference + " (n) | Δpair F1 vs " + reference + " (n) |",
              "|---|---|---|---|---|"]
    for n in names:
        a, f = boot[n]["ari"], boot[n]["pair_f1"]
        if n == reference:
            d = "reference | reference"
        else:
            da, df = diffs[n]["ari"], diffs[n]["pair_f1"]
            d = (f"{da['mean']:+.4f} [{da['lo']:+.4f}, {da['hi']:+.4f}] ({da['n_events']}) | "
                 f"{df['mean']:+.4f} [{df['lo']:+.4f}, {df['hi']:+.4f}] ({df['n_events']})")
        lines.append(f"| {n} | {a[0]:.4f} [{a[1]:.4f}, {a[2]:.4f}] | {f[0]:.4f} [{f[1]:.4f}, {f[2]:.4f}] | {d} |")
    conv = stores[reference].index["conventions"]
    lines += ["", "## Conventions", ""] + [f"- **{k}**: {v}" for k, v in conv.items()]
    lines += ["", "## Reading guide", "",
              "- `all_one_cluster` shows the pair recall/F1 obtainable by merging everything; a method near it has not separated showers.",
              "- `singletons` and `all_unassigned` show the floor; note ARI and pair metrics treat `-1` differently (see conventions).",
              "- `perfect` is the ceiling under whole-LC assignment with the stored truth; `label_shuffle` is the chance level for the true group sizes.",
              "- Energy metrics are dominant-label proxies on sampled LC inputs, not CMS association scores.", ""]
    (out_dir / "report.md").write_text("\n".join(lines))
    payload = {"title": title, "data_source": data_source, "alignment": align, "summary": summary, "summary_all_valid": summary_all,
               "n_common_valid": int(common.sum()), "common_mask_by_metric": {k: int(m.sum()) for k, m in masks.items()},
               "failed_events": failed, "missing_provenance": missing, "controls": ctrl_summary,
               "bootstrap": boot, "paired_differences_vs_reference": diffs, "reference": reference,
               "per_event": {n: rows[n] for n in names}}
    (out_dir / "report.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload
