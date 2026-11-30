"""Tune both distances on validation, freeze them, then score the held-out events."""

from dataclasses import asdict, dataclass
from itertools import groupby
import math
from time import perf_counter

import numpy as np
import torch

from data import batch_indices, collate, stable_seed
from io_utils import atomic_path, read_manifest, sha256, write_csv, write_json
from metrics import (
    build_linkage, cosine_scores, cut_tree, event_metrics, normalize, partition_scores,
    roc_auc, sample_pairs, summarize,
)
from models import Encoder, ModelConfig


MODEL_KINDS = ("transformer", "edgeconv")


@dataclass(frozen=True)
class EvalConfig:
    thresholds: tuple[float, ...] = (0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2,
                                      0.3, 0.45, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0)
    min_cluster_size: int = 1
    truth_overlap_cut: float = 0.7
    reco_overlap_cut: float = 0.5
    pairs_per_class: int = 256


def load_model(path, kind, manifest_digest, run_config, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["manifest_sha256"] != manifest_digest:
        raise ValueError(f"{path}: manifest fingerprint differs")
    if (state["model_config"] != run_config["models"][kind]
            or state["train_config"] != run_config["train"] or state["steps"] < 1):
        raise ValueError(f"{path}: saved configuration differs or no training steps")
    model = Encoder(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != state["parameters"]:
        raise ValueError(f"{path}: parameter count differs")
    return model.to(device).eval(), state


def validate_manifest(manifest, events, config):
    if (manifest["schema_version"] != 1 or manifest["lc_cap"] != config["lc_cap"]
            or manifest["selection_seed"] != config["train"]["seed"]
            or set(manifest["events"]) != set(events)
            or manifest["duplicate_run_lumi_event"]):
        raise ValueError("Manifest metadata differs from the event cache or run configuration")
    for split, partition in events.items():
        entries = manifest["events"][split]
        if len(entries) != len(partition):
            raise ValueError(f"{split}: manifest event count differs")
        seen_files = set(manifest["file_splits"][split])
        for entry, event in zip(entries, partition):
            if (tuple(entry["event_id"]) != event.event_id or entry["file"] not in seen_files
                    or entry["original_nodes"] != event.original_nodes
                    or len(entry["selected_indices"]) != len(event.features)):
                raise ValueError(f"{split}: manifest entry differs for {event.event_id}")


@torch.inference_mode()
def infer_events(models, events, batch_size, device, bf16, check_stop):
    inferred = {kind: [] for kind in models}
    for indices in batch_indices(np.arange(len(events)), batch_size):
        check_stop()
        batch = [events[i] for i in indices]
        features, _, padding = collate(batch, device)
        for kind, model in models.items():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                z = model(features, padding)
            for embeddings, event in zip(z.float().cpu().numpy(), batch):
                unit = normalize(embeddings[:len(event.labels)])
                inferred[kind].append((unit, build_linkage(unit)))
    return inferred


def tune_threshold(events, inferred, config, check_stop):
    sums = {threshold: 0.0 for threshold in config.thresholds}
    n_scored = 0
    for event, (_, tree) in zip(events, inferred):
        check_stop()
        if (event.labels >= 0).sum() < 2:
            continue
        for threshold in sums:
            reco = cut_tree(tree, len(event.labels), threshold, config.min_cluster_size)
            sums[threshold] += partition_scores(reco, event.labels)["ari"]
        n_scored += 1
    if not n_scored:
        raise ValueError("Threshold selection requires a validation event with at least two labelled LCs")
    sweep = [{"threshold": t, "mean_event_ari": total / n_scored, "ari_events": n_scored}
             for t, total in sorted(sums.items())]
    best = max(sweep, key=lambda row: (row["mean_event_ari"], -row["threshold"]))
    return best["threshold"], sweep


def score_partition(partition, entries, events, inferred, thresholds, config, seed, output, check_stop):
    results = {kind: [] for kind in inferred}
    sampled_scores = {kind: [] for kind in inferred}
    for i, (entry, event) in enumerate(zip(entries, events)):
        check_stop()
        pos, neg = sample_pairs(event.labels, config.pairs_per_class,
                                stable_seed("cosine-auc-v1", seed, event.event_id))
        for kind in inferred:
            unit, tree = inferred[kind][i]
            reco = cut_tree(tree, len(event.labels), thresholds[kind], config.min_cluster_size)
            scores = cosine_scores(unit, pos), cosine_scores(unit, neg)
            row = {
                "run": event.event_id[0], "luminosityBlock": event.event_id[1], "event": event.event_id[2],
                "file": entry["file"], "line_index": entry["line_index"],
                "original_lcs": event.original_nodes, "truth_showers_before_cap": event.original_truth_showers,
                "auc_positive_pairs": len(pos), "auc_negative_pairs": len(neg),
                "cosine_roc_auc": roc_auc(*scores),
            }
            row.update(event_metrics(reco, event.labels, event.energy,
                                     config.truth_overlap_cut, config.reco_overlap_cut))
            results[kind].append(row)
            sampled_scores[kind].append(scores)

    overall, by_multiplicity = [], []
    for kind, rows in results.items():
        write_csv(output / f"{partition}_{kind}_events.csv", rows)
        header = {"split": partition, "model": kind, "threshold": thresholds[kind]}
        overall.append({**header, **summarize(rows, sampled_scores[kind])})
        multiplicity = lambda index: rows[index]["truth_showers_before_cap"]
        for n_truth, indices in groupby(sorted(range(len(rows)), key=multiplicity), key=multiplicity):
            group = list(indices)
            by_multiplicity.append({
                **header, "truth_showers_before_cap": n_truth,
                **summarize([rows[i] for i in group], [sampled_scores[kind][i] for i in group]),
            })
    return overall, by_multiplicity


def write_comparison(path, rows, cap):
    fields = {
        "parameters": "Trainable parameters", "checkpoint_steps": "Best checkpoint optimizer steps",
        "threshold": "Frozen cosine distance", "events": "Events", "ari_events": "Events scored by ARI",
        "mean_event_ari": "Mean event ARI", "pair_precision": "Pair precision", "pair_recall": "Pair recall",
        "truth_showers": "Truth showers", "reco_labelled": "Labelled reco objects", "reco_all": "All reco objects",
        "reco_truth_ratio": "Labelled reco/truth ratio", "matched_showers": "One-to-one matches",
        "matching_efficiency": "One-to-one efficiency", "matching_purity": "One-to-one purity",
        "unknown_lc_energy": "Selected unknown LC energy", "unknown_energy_fraction": "Unknown energy fraction",
        "legacy_70pct_truth_efficiency": "Legacy 70% truth-energy efficiency",
        "legacy_squared_energy_purity": "Legacy squared-energy purity",
        "cosine_roc_auc": "Cosine ROC AUC", "auc_positive_pairs": "Sampled same-shower pairs",
        "auc_negative_pairs": "Sampled different-shower pairs",
    }

    def cell(value):
        if value is None:
            return "Undefined"
        return f"{value:,.4f}" if isinstance(value, float) else f"{value:,}"

    cap_text = f"LC cap of {cap} per event." if cap else "All LCs selected."
    lines = ["# CLUEEEE model comparison", "", cap_text]
    splits = {"val": "Validation", "test": "Test"}
    for split, name in splits.items():
        models = {row["model"]: row for row in rows if row["split"] == split}
        if not models:
            continue
        lines.extend(["", f"## {name}", "",
                      "| Metric | Global Transformer | CML-style DynamicEdgeConv |", "| --- | ---: | ---: |"])
        for key, label in fields.items():
            values = " | ".join(cell(models[kind][key]) for kind in MODEL_KINDS)
            lines.append(f"| {label} | {values} |")
    with atomic_path(path) as temporary:
        temporary.write_text("\n".join(lines) + "\n")


def evaluate_run(run_dir, output, events, run_config, device, check_stop, expected_manifest):
    start = perf_counter()
    manifest_path = run_dir / "manifest.json.gz"
    manifest = read_manifest(manifest_path)
    if manifest != expected_manifest:
        raise ValueError("Dataset records, event selection or file split changed from the saved manifest")
    validate_manifest(manifest, events, run_config)
    digest = sha256(manifest_path)
    config = EvalConfig(**run_config["evaluation"])
    models, checkpoints = {}, {}
    for kind in MODEL_KINDS:
        models[kind], state = load_model(run_dir / kind / "best.pt", kind, digest, run_config, device)
        checkpoints[kind] = {key: state[key] for key in ("epoch", "steps", "parameters", "validation_loss")}
    batch_size = run_config["train"].get("microbatch_size") or run_config["train"]["batch_size"]
    bf16 = run_config["train"]["bf16"] and device.type == "cuda"
    inferred = infer_events(models, events["val"], batch_size, device, bf16, check_stop)
    thresholds, sweeps = {}, {}
    for kind in MODEL_KINDS:
        thresholds[kind], sweeps[kind] = tune_threshold(events["val"], inferred[kind], config, check_stop)
    output.mkdir(exist_ok=False)
    write_csv(output / "validation_sweep.csv",
              [{"model": kind, **row} for kind, rows in sweeps.items() for row in rows])
    write_json(output / "thresholds.json", {
        "frozen_on": "val", "tie_break": "Smallest threshold among equal mean event ARIs",
        "manifest_sha256": digest, "lc_cap": run_config["lc_cap"],
        "thresholds": thresholds, "clustering_and_scoring": asdict(config),
    })
    print(f"Frozen validation thresholds: {thresholds}", flush=True)

    overall, groups = score_partition("val", manifest["events"]["val"], events["val"], inferred,
                                      thresholds, config, run_config["train"]["seed"], output, check_stop)
    if "test" in events:
        inferred = infer_events(models, events["test"], batch_size, device, bf16, check_stop)
        test, test_groups = score_partition("test", manifest["events"]["test"], events["test"], inferred,
                                            thresholds, config, run_config["train"]["seed"], output, check_stop)
        overall += test
        groups += test_groups
    for row in overall:
        kind = row["model"]
        row.update({
            "lc_cap": run_config["lc_cap"], "parameters": checkpoints[kind]["parameters"],
            "checkpoint_epoch": checkpoints[kind]["epoch"], "checkpoint_steps": checkpoints[kind]["steps"],
        })
        if not math.isfinite(checkpoints[kind]["validation_loss"]):
            raise ValueError(f"{kind}: non-finite validation loss in best checkpoint")
    write_csv(output / "comparison.csv", overall)
    write_comparison(output / "comparison.md", overall, run_config["lc_cap"])
    write_csv(output / "by_truth_multiplicity.csv", groups)
    summary = {
        "mode": run_config["mode"], "lc_cap": run_config["lc_cap"], "device": str(device),
        "manifest_sha256": digest, "selected_thresholds": thresholds, "checkpoints": checkpoints,
        "metrics": overall, "evaluation_seconds": perf_counter() - start,
    }
    write_json(output / "summary.json", summary)
    return summary
