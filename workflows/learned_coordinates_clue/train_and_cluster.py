"""Small event-local training experiment. All metrics are hard-label diagnostics, not physics validation.

Reuses this repository's independent contract, selection manifests and local attention.
No upstream source, model checkpoint or Soft-CLUE is imported.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from hgcal.data.contract import Event
from hgcal.data.manifest import (
    SelectionManifest,
    SplitManifest,
    apply_selection,
    build_split_manifest,
    sha256_file,
)
from hgcal.metrics import METRICS_VERSION
from hgcal.metrics.partition import pair_metrics

from .local_attention import LocalAttentionEncoder

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = [f"n{n}_delta10" for n in range(2, 6)]
SCORING_PROTOCOL = dict(
    pair_rejected="never-positive",
    truth_unknown="excluded",
    pair_undefined="zero",
    known_energy_denominator="retained-labelled-lc-energy",
    assigned_lc_denominator="all-retained-lcs",
    aggregation="equal-event-means",
)
PREPROCESSING = "centred xyz/[20,20,50],log1p(E)/2; kNN xyz/[10,10,30]; unnormalised R3; raw E CLUE weights"


def source_files():
    return [
        ROOT / "run.py",
        ROOT / "hgcal/__init__.py",
        *sorted((ROOT / "workflows/learned_coordinates_clue").glob("*.py")),
        *sorted((ROOT / "hgcal/data").glob("*.py")),
        *sorted((ROOT / "hgcal/metrics").glob("*.py")),
    ]


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def git(*args):
    # The RCS transfer copies source files without the local Git history.
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def decode(record, source, index):
    """Strictly validate aligned arrays; retain unknown LCs in model and density inputs."""
    lc, gp = record["layer_clusters"], record["genparticles"]
    labels = np.asarray(lc["gen_idx"])
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{source}#{index}: gen_idx must be an integer array")
    n_gen = len(gp["energy"])
    if any(len(v) != n_gen for v in gp.values()):
        raise ValueError(f"{source}#{index}: generator arrays misaligned")
    if ((labels < -1) | (labels >= n_gen)).any():
        raise ValueError(f"{source}#{index}: invalid gen_idx")
    ids = tuple(int(record[k]) for k in ("run", "luminosityBlock", "event"))
    key = f"{source}#{index}@{'/'.join(map(str, ids))}"
    return Event(
        np.column_stack([lc[k] for k in ("x", "y", "z")]),
        lc["E"],
        labels,
        ids,
        meta={"source": source, "record_index": index, "event_key": key},
    ), gp


def prepare(data, output, seed):
    """Audit every raw event, freeze file splits and reject duplicate CMS IDs across chunks."""
    if output.exists():
        raise ValueError(f"Use a new preparation directory: {output}")
    provenance_path = data / "manifest.json"
    provenance = json.loads(provenance_path.read_text())
    paths = sorted(data.glob("*/chunk*/nano_v3_lc_all.jsonl.gz"))
    if len(paths) != 100 or provenance.get("discovered_files") != 100:
        raise ValueError(
            "Expected the supplied 100-chunk snapshot; inspect a different production separately"
        )
    records = provenance["files"]
    recorded_paths = [
        str(Path(x["output"]).relative_to("closeby_layer_clusters")) for x in records
    ]
    if (
        len(records) != 100
        or len(set(recorded_paths)) != 100
        or set(recorded_paths) != {str(p.relative_to(data)) for p in paths}
        or any(x["returncode"] != 0 for x in records)
    ):
        raise ValueError(
            "Extraction manifest does not certify these 100 successful outputs"
        )
    splits = {s: [] for s in ("train", "val", "test")}
    for sample in SAMPLES:
        files = [p for p in paths if p.relative_to(data).parts[0] == sample]
        if len(files) != 25:
            raise ValueError(f"Expected 25 chunks of {sample}")
        files.sort(
            key=lambda p: hashlib.sha256(
                f"{seed}:{p.relative_to(data)}".encode()
            ).hexdigest()
        )
        for name, subset in zip(splits, (files[:17], files[17:21], files[21:])):
            splits[name].extend(subset)
    if sum(map(len, splits.values())) != len(paths):
        raise ValueError("Unexpected sample directories")
    inventory, seen = {}, set()
    for p in paths:
        source = str(p.relative_to(data))
        count = nodes = unknown = 0
        sizes, pdgs = [], set()
        with gzip.open(p, "rt") as stream:
            for index, line in enumerate(stream):
                e, gp = decode(json.loads(line), source, index)
                if e.event_id in seen:
                    raise ValueError(
                        f"Duplicate run/lumi/event {e.event_id}; cannot certify disjoint chunks"
                    )
                seen.add(e.event_id)
                count += 1
                nodes += e.n
                unknown += int((e.labels == -1).sum())
                sizes.append(e.n)
                pdgs.update(int(x) for x in gp.get("pdgId", []))
        if count != 100:
            raise ValueError(f"{source}: expected 100 events, got {count}")
        inventory[source] = {
            "events": count,
            "nodes": nodes,
            "unknown": unknown,
            "min_nodes": min(sizes),
            "max_nodes": max(sizes),
            "pdg_ids": sorted(pdgs),
        }
    output.mkdir(parents=True)
    manifest = build_split_manifest(
        data,
        splits,
        "per-sample sha256(seed:relative_path) sort; 17/4/4 chunks",
        seed,
        "New exploratory split; prior supplied runs may have seen these events. Test not loaded by training.",
    )
    manifest.preprocessing_id = PREPROCESSING
    manifest.write(output / "splits.json")
    report = {
        "status": "complete",
        "data_dir": str(data),
        "manifest_sha256": sha256_file(provenance_path),
        "input_directory_as_recorded": provenance["input_directory"],
        "events": len(seen),
        "nodes": sum(x["nodes"] for x in inventory.values()),
        "unknown_nodes": sum(x["unknown"] for x in inventory.values()),
        "files": inventory,
        "duplicate_run_lumi_event": 0,
        "truth_limit": "gen_idx; inferred CP-to-GEN mapping, no fractional truth available",
    }
    save(output / "audit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))


def load_subset(data, manifest, split, count, max_nodes, seed):
    """Round robin across all split chunks, hence multiplicities; fixed label-blind LC subsets."""
    selection = SelectionManifest(split, max_nodes, seed)
    result = []
    # Group by chunk rank then sample, so even a four-event smoke covers all samples.
    by_sample = [
        sorted(
            (f for f in manifest.files[split] if Path(f["path"]).parts[0] == sample),
            key=lambda f: f["path"],
        )
        for sample in SAMPLES
    ]
    paths = [
        entry
        for group in itertools.zip_longest(*by_sample)
        for entry in group
        if entry is not None
    ]
    with ExitStack() as stack:
        streams = [
            (entry, stack.enter_context(gzip.open(data / entry["path"], "rt")))
            for entry in paths
        ]
        for index in itertools.count():
            any_line = False
            for entry, stream in streams:
                line = stream.readline()
                if not line:
                    continue
                any_line = True
                e, _ = decode(json.loads(line), entry["path"], index)
                if e.n < 2:
                    raise ValueError(f"Empty/tiny event {e.meta['event_key']}")
                idx = selection.add(e, entry["sha256"])
                result.append(apply_selection(e, idx))
                if len(result) == count:
                    return result, selection
            if not any_line:
                raise ValueError(
                    f"Requested {count} {split} events; only {len(result)} available"
                )


def margin_loss(z, labels):
    """Uniform event-local hard-label hinge objective, independently implemented.

    Equal shower weighting, no fabricated energy fractions. radius .5, centre gap 3.
    Unknown nodes do not enter the loss but remain in the encoder's input graph.
    """
    groups = torch.unique(labels[labels >= 0])
    if not len(groups):
        return z.sum() * 0
    centres, pulls = [], []
    for group in groups:
        points = z[labels == group]
        centre = points.mean(0)
        centres.append(centre)
        pulls.append(
            torch.relu(torch.linalg.vector_norm(points - centre, dim=1) - 0.5)
            .square()
            .mean()
        )
    centres = torch.stack(centres)
    push = (
        torch.relu(3.0 - torch.pdist(centres)).square().mean()
        if len(groups) > 1
        else z.sum() * 0
    )
    return torch.stack(pulls).mean() + push + 1e-3 * centres.square().sum(1).mean()


def hard_clue(coords, energy, dc, rhoc):
    """Established CPU serial implementation only. No in-house CLUE approximation."""
    import CLUEstering

    if version("CLUEstering") != "2.14.0":
        raise RuntimeError("Require CLUEstering==2.14.0; do not guess API semantics")
    coords = np.asarray(coords, dtype=np.float32)
    energy = np.asarray(energy, dtype=np.float32)
    if coords.shape != (len(energy), 3) or not np.isfinite(coords).all():
        raise ValueError("CLUE expects finite (N,3) coordinates")
    clusterer = CLUEstering.clusterer(dc, rhoc, dc * 3, dc * 3)
    clusterer.choose_kernel("flat", [0.5])
    clusterer.read_data(
        [np.ascontiguousarray(coords[:, i]) for i in range(3)] + [energy]
    )
    clusterer.run_clue(backend="cpu serial")
    return np.asarray(clusterer.cluster_ids, dtype=np.int64).copy()


def diagnostics(labels, pred, energy):
    """Hard-label pair F1 counts outliers as unassigned, never as one reconstructed shower."""
    pred = np.asarray(pred)
    if pred.dtype.kind == "f" and np.equal(pred, np.floor(pred)).all():
        pred = pred.astype(np.int64)
    known = labels >= 0
    y, p, w = labels[known], pred[known], energy[known]
    return {
        "pair_f1": pair_metrics(labels, pred, undefined="zero")["pair_f1"],
        "assigned_lc_fraction": float((pred >= 0).mean()),
        "known_energy_coverage": float(w[p >= 0].sum() / w.sum()) if w.sum() else 0.0,
        "n_clusters": int(len(np.unique(pred[pred >= 0]))),
        "known_nodes": int(len(y)),
    }


def tensors(e, device):
    return (
        torch.from_numpy(e.features()).to(device),
        torch.from_numpy(e.graph_coordinates()).to(device),
        torch.from_numpy(e.labels).to(device),
    )


def embeddings(model, events, device):
    model.eval()
    with torch.no_grad():
        return [model(*tensors(e, device)[:2]).cpu().numpy() for e in events]


def evaluate(events, coords, dc, rhoc):
    rows = []
    for e, z in zip(events, coords):
        pred = hard_clue(z, e.energy, dc, rhoc)
        rows.append(diagnostics(e.labels, pred, e.energy))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, rows


def train(args):
    out, data = args.output.resolve(), args.data.resolve()
    if out.exists():
        raise ValueError(f"Refusing to overwrite run {out}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable; run inside a GPU PBS allocation"
        )
    manifest = SplitManifest.read(args.prepared / "splits.json")
    manifest.verify(data)  # validates all source hashes; does not decode test events
    if manifest.preprocessing_id != PREPROCESSING:
        raise ValueError("Preprocessing mismatch")
    out.mkdir(parents=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
        force=True,
    )
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    tracked_sources = source_files()
    metadata = {
        "status": "started",
        "metrics_version": METRICS_VERSION,
        "scoring_protocol": SCORING_PROTOCOL,
        "utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "git_head": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "source_hashes": {
            str(p.relative_to(ROOT)): sha256_file(p) for p in tracked_sources
        },
        "split_sha256": sha256_file(args.prepared / "splits.json"),
        "audit_sha256": sha256_file(args.prepared / "audit.json"),
        "preprocessing": PREPROCESSING,
        "versions": {p: version(p) for p in ("torch", "numpy", "CLUEstering")},
        "python": sys.version,
        "platform": platform.platform(),
        "pbs_jobid": os.environ.get("PBS_JOBID"),
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "selection": "fixed label-blind subsets for train and validation; no full-event claims",
        "test": "not decoded by training; prior supplied model exposure unknown",
    }
    save(out / "run.json", metadata)
    try:
        tr, ts = load_subset(
            data, manifest, "train", args.train_events, args.max_nodes, args.seed
        )
        val, vs = load_subset(
            data, manifest, "val", args.val_events, args.max_nodes, args.seed
        )
        ts.write(out / "train_selection.jsonl")
        vs.write(out / "val_selection.jsonl")
        if not any(len(np.unique(e.labels[e.labels >= 0])) >= 2 for e in tr):
            raise RuntimeError("Training subset has no event with >=2 known groups")
        model = LocalAttentionEncoder(
            hidden=64,
            layers=2,
            heads=4,
            k=16,
            embedding_dim=3,
            dropout=0.0,
            normalize_output=False,
        ).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        # Fixed a priori readout; diagnostic only. Independent raw/latent parameter tuning is later work.
        raw_z = [e.graph_coordinates() for e in val]
        initial_z = embeddings(model, val, args.device)
        baseline = {
            "raw_scaled_xyz": evaluate(val, raw_z, 1.0, 1.0)[0],
            "untrained_latent": evaluate(val, initial_z, 1.0, 1.0)[0],
            "all_merged": [
                diagnostics(e.labels, np.zeros(e.n, dtype=int), e.energy) for e in val
            ],
            "all_outlier": [
                diagnostics(e.labels, np.full(e.n, -1), e.energy) for e in val
            ],
            "warning": "Untuned sanity checks on identical LC subsets; not a Max raw baseline reproduction",
        }
        save(out / "baseline_check.json", baseline)
        logging.info("Baseline check: %s", baseline)
        best = float("inf")
        history = []
        started = time.monotonic()
        for epoch in range(args.epochs):
            model.train()
            losses = []
            grad_norms = []
            order = np.random.default_rng(args.seed + epoch).permutation(len(tr))
            for start in range(0, len(order), args.accumulation):
                optimizer.zero_grad(set_to_none=True)
                group = order[start : start + args.accumulation]
                for i in group:
                    f, xyz, y = tensors(tr[i], args.device)
                    loss = margin_loss(model(f, xyz), y)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss")
                    (loss / len(group)).backward()
                    losses.append(loss.item())
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                grad_norms.append(float(norm))
                optimizer.step()
            zval = embeddings(model, val, args.device)
            vl = float(
                np.mean(
                    [
                        margin_loss(
                            torch.from_numpy(z), torch.from_numpy(e.labels)
                        ).item()
                        for e, z in zip(val, zval)
                    ]
                )
            )
            if not np.isfinite(vl) or max(grad_norms) <= 0:
                raise RuntimeError("Invalid validation loss or no training gradient")
            readout = evaluate(val, zval, 1.0, 1.0)[0]
            row = {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "val_loss": vl,
                "max_grad_norm_before_clip": max(grad_norms),
                "val_hard_clue": readout,
                "elapsed_seconds": time.monotonic() - started,
            }
            history.append(row)
            with (out / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            logging.info("Epoch: %s", row)
            if vl < best:
                best = vl
                torch.save(model.state_dict(), out / "best.pt")
                best_epoch = epoch + 1
        model.load_state_dict(
            torch.load(out / "best.pt", map_location=args.device, weights_only=True)
        )
        best_z = embeddings(model, val, args.device)
        metrics, rows = evaluate(val, best_z, 1.0, 1.0)
        with (out / "predictions.jsonl").open("w") as stream:
            for e, z, raw, initial, row in zip(val, best_z, raw_z, initial_z, rows):
                stream.write(
                    json.dumps(
                        {
                            "event_key": e.meta["event_key"],
                            "selection_digest": e.meta["selection_digest"],
                            "lc_indices": e.meta["original_lc_indices"].tolist(),
                            "source_sha256": vs.entries[e.meta["event_key"]][
                                "source_sha256"
                            ],
                            "coords": z.tolist(),
                            "truth": e.labels.tolist(),
                            "energy": e.energy.tolist(),
                            "learned_labels": hard_clue(z, e.energy, 1.0, 1.0).tolist(),
                            "raw_labels": hard_clue(raw, e.energy, 1.0, 1.0).tolist(),
                            "untrained_labels": hard_clue(
                                initial, e.energy, 1.0, 1.0
                            ).tolist(),
                            "diagnostics": row,
                        }
                    )
                    + "\n"
                )
        summary = {
            "status": "complete",
            "best_epoch": best_epoch,
            "best_val_loss": best,
            "checkpoint_selection": "validation margin loss, not clustering or physics metrics",
            "validation_hard_clue": metrics,
            "epochs": len(history),
            "readout": {
                "dc": 1.0,
                "rhoc": 1.0,
                "outlier_distance": 3.0,
                "seeding_distance": 3.0,
                "kernel": "flat(0.5)",
                "weights": "raw LC E",
                "backend": "cpu serial",
            },
            "limits": "subset pilot; inferred hard truth; untuned readout; no physics validation; test untouched",
        }
        save(out / "summary.json", summary)
        metadata["status"] = "complete"
        save(out / "run.json", metadata)
        logging.info("Complete: %s", summary)
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        save(out / "run.json", metadata)
        logging.exception("Pilot failed")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "train"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=ROOT / "local/pilot-data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-events", type=int, default=8)
    parser.add_argument("--val-events", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=256)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for name in (
        "epochs",
        "train_events",
        "val_events",
        "max_nodes",
        "accumulation",
        "threads",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.mode == "prepare":
        prepare(args.data.resolve(), args.output.resolve(), args.seed)
    else:
        train(args)
