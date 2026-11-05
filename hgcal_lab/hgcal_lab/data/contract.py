"""Event data contract shared by every route (CLUEEEE-compatible, independently written).

Schema of the supplied JSONL.gz (observed read-only): each line is a JSON record with
``layer_clusters`` {x, y, z, E, gen_idx} arrays and ``genparticles`` {energy}; ids in
run/luminosityBlock/event. ``gen_idx`` is an event-local group id; -1 = unknown
association (excluded from supervision and metrics, never treated as a shower).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
from typing import Iterator

import numpy as np

FEATURE_SCALE = np.array([20.0, 20.0, 50.0], dtype=np.float32)
GRAPH_SCALE = np.array([10.0, 10.0, 30.0], dtype=np.float32)


@dataclass
class Event:
    xyz: np.ndarray            # (N, 3) float32, physical coordinates [cm]
    energy: np.ndarray         # (N,) float32, >= 0
    labels: np.ndarray         # (N,) int64 event-local group id, -1 unknown
    event_id: tuple = (0, 0, 0)
    layer: np.ndarray | None = None  # optional (N,) int layer index; None if not validated
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.energy = np.asarray(self.energy, dtype=np.float32)
        self.labels = np.asarray(self.labels, dtype=np.int64)
        n = self.xyz.shape[0]
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3:
            raise ValueError("xyz must be (N, 3)")
        if self.energy.shape != (n,) or self.labels.shape != (n,):
            raise ValueError("energy and labels must be (N,)")
        if not np.isfinite(self.xyz).all() or not np.isfinite(self.energy).all() or (self.energy < 0).any():
            raise ValueError("non-finite coordinates/energy or negative energy")
        if (self.labels < -1).any():
            raise ValueError("labels must be >= -1")

    @property
    def n(self) -> int:
        return int(self.xyz.shape[0])

    def known(self) -> np.ndarray:
        return self.labels >= 0

    def features(self) -> np.ndarray:
        """Label-blind 4-d node features: centred/scaled position and log energy.

        Matches the supplied baseline's transform so routes share inputs.
        """
        w = np.clip(self.energy, 0, None)
        centre = (self.xyz * w[:, None]).sum(0) / max(float(w.sum()), 1e-8) if w.sum() > 0 else self.xyz.mean(0)
        rel = self.xyz - centre
        return np.concatenate([rel / FEATURE_SCALE, (np.log1p(self.energy) / 2.0)[:, None]], axis=1).astype(np.float32)

    def graph_coordinates(self) -> np.ndarray:
        w = np.clip(self.energy, 0, None)
        centre = (self.xyz * w[:, None]).sum(0) / max(float(w.sum()), 1e-8) if w.sum() > 0 else self.xyz.mean(0)
        return ((self.xyz - centre) / GRAPH_SCALE).astype(np.float32)

    def clue_weights(self, power: float = 0.5) -> np.ndarray:
        e = np.clip(self.energy, 1e-6, None)
        w = np.power(e / max(float(e.mean()), 1e-6), power)
        w = np.clip(w, 0.1, 10.0)
        return (w / w.mean()).astype(np.float32)

    def permuted(self, perm: np.ndarray) -> "Event":
        return Event(self.xyz[perm], self.energy[perm], self.labels[perm], self.event_id,
                     None if self.layer is None else self.layer[perm], dict(self.meta))

    def subsample(self, max_nodes: int, rng: np.random.Generator) -> "Event":
        """Label-blind uniform node subsample (as the supplied baseline caps at 256)."""
        if self.n <= max_nodes:
            return self
        idx = np.sort(rng.choice(self.n, size=max_nodes, replace=False))
        out = self.permuted(idx)
        out.meta["original_nodes"] = self.n
        out.meta["sampled_indices"] = idx
        return out


def read_jsonl_gz(path: str | Path, max_events: int | None = None, *, source: str | None = None,
                  source_sha256: str | None = None) -> Iterator[Event]:
    """Stream events from one CLUEEEE-format file; validates like the supplied cache builder.

    ``meta`` carries provenance: ``source`` (data-dir-relative path, default: file name),
    ``record_index`` (0-based line number) and ``event_key`` (see ``data/manifest.py``).
    """
    count = 0
    source = source if source is not None else Path(path).name
    with gzip.open(path, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            lc = record["layer_clusters"]
            xyz = np.column_stack([lc["x"], lc["y"], lc["z"]])
            energy = np.asarray(lc["E"], dtype=np.float32)
            labels = np.asarray(lc["gen_idx"], dtype=np.int64)
            ngen = len(record["genparticles"]["energy"])
            if ((labels < -1) | (labels >= ngen)).any():
                raise ValueError(f"{path}: gen_idx out of range")
            event_id = (record.get("run", 0), record.get("luminosityBlock", 0), record.get("event", count))
            meta = {"n_gen": ngen, "gen_energy": list(record["genparticles"]["energy"]), "source": source,
                    "record_index": count, "event_key": f"{source}#{count}@{int(event_id[0])}/{int(event_id[1])}/{int(event_id[2])}"}
            if source_sha256:
                meta["source_sha256"] = source_sha256
            yield Event(xyz, energy, labels, event_id, meta=meta)
            count += 1
            if max_events is not None and count >= max_events:
                return


def write_jsonl_gz(path: str | Path, events: list[Event]) -> None:
    """Write events in the same schema (used for tests and synthetic fixtures)."""
    with gzip.open(path, "wt") as stream:
        for e in events:
            n_gen = int(e.meta.get("n_gen", e.labels.max() + 1 if e.n else 0))
            record = {
                "run": e.event_id[0], "luminosityBlock": e.event_id[1], "event": e.event_id[2],
                "layer_clusters": {"x": e.xyz[:, 0].tolist(), "y": e.xyz[:, 1].tolist(), "z": e.xyz[:, 2].tolist(),
                                    "E": e.energy.tolist(), "gen_idx": e.labels.tolist()},
                "genparticles": {"energy": list(e.meta.get("gen_energy", [1.0] * n_gen))},
            }
            stream.write(json.dumps(record) + "\n")
