"""CLUEEEE file splits, deterministic LC selection and per-event batches."""

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


SPLIT_SEED = 42
UNKNOWN = -1
PADDING = -2


@dataclass
class Event:
    event_id: tuple[int, int, int]
    features: np.ndarray
    energy: np.ndarray
    labels: np.ndarray
    original_nodes: int
    original_truth_showers: int
    has_positive: bool


def stable_seed(purpose, seed, event_id):
    key = ":".join(map(str, (purpose, seed, *event_id)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def split_files(data_dir):
    """Louis's seed-42 split, with a single sample for flat fixture directories."""
    groups = {}
    for file in sorted(data_dir.rglob("*.jsonl.gz")):
        relative = file.relative_to(data_dir)
        sample = relative.parts[0] if len(relative.parts) > 1 else "."
        groups.setdefault(sample, []).append(relative.as_posix())
    if not groups:
        raise FileNotFoundError(f"No .jsonl.gz files under {data_dir}")

    rng = np.random.default_rng(SPLIT_SEED)
    splits = {name: [] for name in ("train", "val", "test")}
    for sample, paths in sorted(groups.items()):
        if len(paths) < 3:
            raise ValueError(f"{sample}: need at least three files for disjoint splits")
        shuffled = [paths[i] for i in rng.permutation(len(paths))]
        n_val = max(1, round(0.12 * len(paths)))
        n_test = max(1, round(0.08 * len(paths)))
        splits["val"].extend(shuffled[:n_val])
        splits["test"].extend(shuffled[n_val:n_val + n_test])
        splits["train"].extend(shuffled[n_val + n_test:])
    return splits


def select_indices(n_nodes, cap, seed, event_id):
    if cap == 0 or n_nodes <= cap:
        return np.arange(n_nodes)
    rng = np.random.default_rng(stable_seed("lc-selection-v1", seed, event_id))
    return np.sort(rng.choice(n_nodes, size=cap, replace=False))


def parse_event(record, cap, seed):
    event_id = tuple(int(record[key]) for key in ("run", "luminosityBlock", "event"))
    lc = record["layer_clusters"]
    n_nodes = len(lc["x"])
    indices = select_indices(n_nodes, cap, seed, event_id)
    values = np.asarray([lc[key] for key in ("x", "y", "z", "E")], dtype=np.float32).T
    raw_labels = np.asarray(lc["gen_idx"])
    if values.shape != (n_nodes, 4) or raw_labels.shape != (n_nodes,):
        raise ValueError("Invalid LC column shapes")
    if n_nodes and raw_labels.dtype.kind not in "iu":
        raise ValueError("gen_idx must contain integers")
    if not np.isfinite(values).all() or (values[:, 3] < 0).any():
        raise ValueError("LC coordinates and energies must be finite and energy nonnegative")

    labels = raw_labels[indices].astype(np.int64)
    labels[labels < 0] = UNKNOWN
    known = labels[labels >= 0]
    features = np.ascontiguousarray(values[indices])
    energy = features[:, 3].copy()
    features[:, :3] /= 300.0
    features[:, 3] = np.log1p(energy)
    event = Event(event_id, features, energy, labels, n_nodes,
                  len(np.unique(raw_labels[raw_labels >= 0])),
                  len(np.unique(known)) < len(known))
    return event, indices


def scan_dataset(data_dir, cap, seed, limits, check_stop=lambda: None):
    """Read each active file once. Omitted partitions are never opened."""
    splits = split_files(data_dir)
    events = {}
    entries = {}
    seen = {}
    for split, limit in limits.items():
        events[split] = []
        entries[split] = []
        for relative in splits[split]:
            if limit is not None and len(events[split]) >= limit:
                break
            with gzip.open(data_dir / relative, "rb") as stream:
                for line_index, line in enumerate(stream):
                    check_stop()
                    try:
                        event, indices = parse_event(json.loads(line), cap, seed)
                    except (KeyError, ValueError, TypeError) as exc:
                        raise ValueError(f"{relative}:{line_index + 1}: {exc}") from exc
                    identity = event.event_id
                    here = f"{split}/{relative}:{line_index + 1}"
                    if identity in seen:
                        raise ValueError(f"Duplicate run/lumi/event {identity}: {seen[identity]} and {here}")
                    seen[identity] = here
                    events[split].append(event)
                    entries[split].append({
                        "file": relative, "line_index": line_index, "event_id": list(identity),
                        "original_nodes": event.original_nodes, "selected_indices": indices.tolist(),
                        "record_sha256": hashlib.sha256(line).hexdigest(),
                    })
                    if limit is not None and len(events[split]) >= limit:
                        break
        if not events[split]:
            raise ValueError(f"No events in {split}")
        print(f"Scanned {split}: {len(events[split])} events, "
              f"{sum(len(event.labels) for event in events[split]):,} selected LCs", flush=True)
    manifest = {
        "schema_version": 1, "split_seed": SPLIT_SEED, "selection_seed": seed,
        "lc_cap": cap, "file_splits": splits, "scan_limits": limits, "events": entries,
        "duplicate_run_lumi_event": 0,
    }
    return events, manifest


def epoch_order(n_events, seed, epoch):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(n_events)


def batch_indices(order, batch_size):
    return (order[start:start + batch_size] for start in range(0, len(order), batch_size))


def collate(events, device):
    features = pad_sequence([torch.from_numpy(event.features) for event in events], batch_first=True)
    labels = pad_sequence([torch.from_numpy(event.labels) for event in events], batch_first=True,
                          padding_value=PADDING)
    lengths = torch.tensor([len(event.features) for event in events])
    padding = torch.arange(features.shape[1]) >= lengths[:, None]
    return features.to(device), labels.to(device), padding.to(device)


def existing_directory(value):
    directory = Path(value).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return directory
