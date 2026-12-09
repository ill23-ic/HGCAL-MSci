"""Prediction export store with event and LC-selection identities.

Records retain truth, energy, labels and optional embeddings. The storage format
is compatible with historical grouping-lab stores; scoring is declared separately
and is not performed by this module.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from hgcal.data.contract import Event
from hgcal.data.manifest import (
    PREPROCESSING_ID,
    MismatchError,
    event_key,
    selection_digest,
)

STORE_VERSION = 1
CONVENTIONS = {
    "truth_unknown": "-1 = unknown association; not a truth shower",
    "pred_unassigned": "-1 = unassigned/noise",
    "indices": "original_lc_indices are 0-based positions in the source event's layer_clusters arrays, in evaluated order",
    "scoring": "storage does not evaluate predictions; see scoring_protocol for this export",
}


@dataclass
class PredictionRecord:
    event_key: str
    split: str
    original_lc_indices: np.ndarray
    truth_labels: np.ndarray
    energy: np.ndarray
    labels: np.ndarray | None = None  # predicted assignment, -1 unassigned
    embedding: np.ndarray | None = None  # (N, D) saved for replay
    scores: np.ndarray | None = None  # (N,) optional learned/derived per-node score
    source_sha256: str | None = None
    original_nodes: int | None = None
    evaluation_status: str = "ok"
    timing: dict = field(default_factory=dict)
    readout_parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        self.original_lc_indices = np.asarray(self.original_lc_indices, dtype=np.int64)
        self.truth_labels = np.asarray(self.truth_labels, dtype=np.int64)
        self.energy = np.asarray(self.energy, dtype=np.float32)
        n = self.original_lc_indices.shape[0]
        if self.truth_labels.shape != (n,) or self.energy.shape != (n,):
            raise MismatchError(
                f"{self.event_key}: indices/truth/energy length mismatch"
            )
        for name in ("labels", "scores"):
            v = getattr(self, name)
            if v is not None:
                v = np.asarray(v, dtype=np.int64 if name == "labels" else np.float32)
                if v.shape != (n,):
                    raise MismatchError(
                        f"{self.event_key}: {name} has shape {v.shape}, expected ({n},)"
                    )
                setattr(self, name, v)
        if self.embedding is not None:
            self.embedding = np.asarray(self.embedding, dtype=np.float32)
            if self.embedding.ndim != 2 or self.embedding.shape[0] != n:
                raise MismatchError(f"{self.event_key}: embedding must be (N, D)")

    @property
    def node_count(self) -> int:
        return int(self.original_lc_indices.shape[0])

    @property
    def selection_digest(self) -> str:
        return selection_digest(self.original_lc_indices)

    def identity(self) -> dict:
        return {
            "event_key": self.event_key,
            "selection_digest": self.selection_digest,
            "node_count": self.node_count,
        }


def record_from_event(
    e: Event,
    split: str,
    *,
    labels=None,
    embedding=None,
    scores=None,
    status: str = "ok",
    timing: dict | None = None,
    readout_parameters: dict | None = None,
) -> PredictionRecord:
    """Build a record from an Event produced by ``manifest.apply_selection`` (or a full event)."""
    idx = e.meta.get("original_lc_indices")
    if idx is None:
        idx = np.arange(e.n, dtype=np.int64)
    return PredictionRecord(
        event_key(e),
        split,
        idx,
        e.labels,
        e.energy,
        labels=labels,
        embedding=embedding,
        scores=scores,
        source_sha256=e.meta.get("source_sha256"),
        original_nodes=int(e.meta.get("original_nodes", e.n)),
        evaluation_status=status,
        timing=timing or {},
        readout_parameters=readout_parameters or {},
    )


class PredictionStore:
    """Append-only writer / reader of prediction shards."""

    def __init__(self, directory: str | Path, index: dict):
        self.dir = Path(directory)
        self.index = index

    # ------------------------------------------------------------------ writing
    @classmethod
    def create(
        cls,
        directory: str | Path,
        *,
        model_id: str,
        objective_id: str,
        readout_id: str,
        split: str,
        data_source: str,
        readout_parameters: dict | None = None,
        coordinate_normalization: str = "l2",
        preprocessing_id: str = PREPROCESSING_ID,
        checkpoint_sha256: str | None = None,
        selection_manifest_digest: str | None = None,
        shard_size: int = 200,
        extra: dict | None = None,
        provenance: dict | None = None,
        overwrite: bool = False,
        scoring_protocol: dict | None = None,
    ) -> "PredictionStore":
        """``provenance`` for trained models: {"checkpoint_sha256", "config" (training config dict),
        "code_sha256" (hash of the training code), optional "source"}; required by compare_report for
        non-synthetic trained-model stores."""
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()) and not overwrite:
            raise FileExistsError(f"{directory} is not empty")
        directory.mkdir(parents=True, exist_ok=True)
        index = {
            "version": STORE_VERSION,
            "model_id": model_id,
            "objective_id": objective_id,
            "readout_id": readout_id,
            "readout_parameters": readout_parameters or {},
            "coordinate_normalization": coordinate_normalization,
            "preprocessing_id": preprocessing_id,
            "checkpoint_sha256": checkpoint_sha256,
            "split": split,
            "data_source": data_source,
            "selection_manifest_digest": selection_manifest_digest,
            "conventions": dict(CONVENTIONS),
            "shards": [],
            "n_events": 0,
            "status_counts": {},
            "shard_size": shard_size,
            "extra": extra or {},
            "provenance": {
                **(
                    {"checkpoint_sha256": checkpoint_sha256}
                    if checkpoint_sha256
                    else {}
                ),
                **(provenance or {}),
            },
            "scoring_protocol": scoring_protocol
            or {"status": "not_evaluated_by_store"},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        store = cls(directory, index)
        store._buffer: list[PredictionRecord] = []
        store._write_index()
        return store

    def add(self, rec: PredictionRecord) -> None:
        if rec.split != self.index["split"]:
            raise MismatchError(
                f"record split {rec.split} != store split {self.index['split']}"
            )
        self._buffer.append(rec)
        if len(self._buffer) >= self.index["shard_size"]:
            self._flush()

    def close(self) -> "PredictionStore":
        if getattr(self, "_buffer", None):
            self._flush()
        self._write_index()
        return self

    def _flush(self) -> None:
        recs, self._buffer = self._buffer, []
        k = len(self.index["shards"])
        name = f"shard_{k:04d}"
        offsets = np.cumsum([0] + [r.node_count for r in recs]).astype(np.int64)
        arrays = {
            "offsets": offsets,
            "event_key": np.array([r.event_key for r in recs]),
            "selection_digest": np.array([r.selection_digest for r in recs]),
            "indices": np.concatenate([r.original_lc_indices for r in recs]),
            "truth": np.concatenate([r.truth_labels for r in recs]),
            "energy": np.concatenate([r.energy for r in recs]),
        }
        for fld in ("labels", "scores", "embedding"):
            vals = [getattr(r, fld) for r in recs]
            if all(v is not None for v in vals):
                arrays[fld] = np.concatenate(vals)
            elif any(v is not None for v in vals):
                raise MismatchError(
                    f"shard {name}: field {fld} present for some events only"
                )
        np.savez_compressed(self.dir / f"{name}.npz", **arrays)
        side = [
            {
                "event_key": r.event_key,
                "source_sha256": r.source_sha256,
                "original_nodes": r.original_nodes,
                "node_count": r.node_count,
                "evaluation_status": r.evaluation_status,
                "timing": r.timing,
                "readout_parameters": r.readout_parameters,
            }
            for r in recs
        ]
        (self.dir / f"{name}.json").write_text(json.dumps(side))
        self.index["shards"].append(name)
        self.index["n_events"] += len(recs)
        for r in recs:
            self.index["status_counts"][r.evaluation_status] = (
                self.index["status_counts"].get(r.evaluation_status, 0) + 1
            )
        self._write_index()

    def _write_index(self) -> None:
        tmp = self.dir / "index.json.tmp"
        tmp.write_text(json.dumps(self.index, indent=2))
        tmp.replace(self.dir / "index.json")

    # ------------------------------------------------------------------ reading
    @classmethod
    def open(cls, directory: str | Path) -> "PredictionStore":
        directory = Path(directory)
        index = json.loads((directory / "index.json").read_text())
        if index.get("version") != STORE_VERSION:
            raise MismatchError(
                f"{directory}: unsupported store version {index.get('version')}"
            )
        return cls(directory, index)

    def __iter__(self) -> Iterator[PredictionRecord]:
        for name in self.index["shards"]:
            arrays = np.load(self.dir / f"{name}.npz", allow_pickle=False)
            side = json.loads((self.dir / f"{name}.json").read_text())
            off = arrays["offsets"]
            for i, meta in enumerate(side):
                a, b = int(off[i]), int(off[i + 1])
                rec = PredictionRecord(
                    str(arrays["event_key"][i]),
                    self.index["split"],
                    arrays["indices"][a:b],
                    arrays["truth"][a:b],
                    arrays["energy"][a:b],
                    labels=arrays["labels"][a:b] if "labels" in arrays else None,
                    embedding=arrays["embedding"][a:b]
                    if "embedding" in arrays
                    else None,
                    scores=arrays["scores"][a:b] if "scores" in arrays else None,
                    source_sha256=meta["source_sha256"],
                    original_nodes=meta["original_nodes"],
                    evaluation_status=meta["evaluation_status"],
                    timing=meta["timing"],
                    readout_parameters=meta["readout_parameters"],
                )
                if rec.selection_digest != str(arrays["selection_digest"][i]):
                    raise MismatchError(
                        f"{rec.event_key}: stored selection digest does not match stored indices"
                    )
                yield rec

    def identities(self) -> dict[str, str]:
        return {r.event_key: r.selection_digest for r in self}

    def __len__(self) -> int:
        return int(self.index["n_events"])
