"""Stable identities, frozen split/selection manifests and mismatch rejection.

Why: split membership alone does not make two methods comparable. Every compared prediction must
name the event it came from (``event_key``) and the exact LC indices it evaluated, in order
(``selection_digest``). Two predictions with different digests are different inputs and must not be
averaged into one table.

event_key   = "<rel_path>#<record_index>@<run>/<lumi>/<event>"  (run/lumi/event alone is NOT assumed
              globally unique across independently produced files).
digests     = sha256 of file bytes (source) and of the int64 index array in evaluated order (selection).
selection   = label-blind: uses only the node count, the event key and a seed; never truth multiplicity.
RNG seeding = sha256-derived integers, never Python's process-randomised ``hash()``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .contract import Event

MANIFEST_VERSION = 1
PREPROCESSING_ID = "lc_contract_v1:features(rel_xyz/[20,20,50],log1p(E)/2);graph(rel_xyz/[10,10,30]);clue_w(E^0.5,clip[0.1,10])"


class MismatchError(ValueError):
    """Raised when two artifacts do not describe the same evaluated inputs."""


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def selection_digest(indices: np.ndarray) -> str:
    """Digest of the evaluated LC indices IN ORDER (reordering the same set gives a different digest)."""
    idx = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(idx.tobytes()).hexdigest()


def make_event_key(rel_path: str, record_index: int, event_id: tuple) -> str:
    run, lumi, ev = (int(v) for v in event_id)
    return f"{rel_path}#{int(record_index)}@{run}/{lumi}/{ev}"


def event_key(e: Event) -> str:
    """Key stored by the reader in ``e.meta['event_key']``; falls back to ids only (flagged) for in-memory events."""
    k = e.meta.get("event_key")
    if k:
        return k
    return make_event_key(
        e.meta.get("source", "<memory>"), e.meta.get("record_index", -1), e.event_id
    )


def stable_rng(*parts) -> np.random.Generator:
    """Deterministic generator from strings/ints via sha256 (process-independent)."""
    seed_bytes = hashlib.sha256(
        "|".join(str(p) for p in parts).encode("utf-8")
    ).digest()
    return np.random.default_rng(np.frombuffer(seed_bytes[:16], dtype=np.uint64))


def stable_selection(
    key: str, n: int, max_nodes: int, seed: int, epoch: int | None = None
) -> np.ndarray:
    """Label-blind uniform subsample of ``range(n)``; sorted so original order is preserved.

    epoch=None -> the fixed evaluation selection; an int -> the per-epoch training resample.
    """
    if max_nodes <= 0 or n <= max_nodes:
        return np.arange(n, dtype=np.int64)
    rng = stable_rng(
        "hgcal_lab.selection",
        MANIFEST_VERSION,
        key,
        seed,
        "eval" if epoch is None else f"epoch{epoch}",
    )
    return np.sort(rng.choice(n, size=max_nodes, replace=False)).astype(np.int64)


def apply_selection(e: Event, indices: np.ndarray) -> Event:
    """Return the event restricted to ``indices`` (in that order) with full provenance in ``meta``."""
    idx = np.asarray(indices, dtype=np.int64)
    if (
        idx.ndim != 1
        or (idx < 0).any()
        or (idx >= e.n).any()
        or len(np.unique(idx)) != len(idx)
    ):
        raise MismatchError(f"selection indices invalid for event with {e.n} nodes")
    out = (
        e.permuted(idx)
        if not (len(idx) == e.n and (idx == np.arange(e.n)).all())
        else Event(
            e.xyz.copy(),
            e.energy.copy(),
            e.labels.copy(),
            e.event_id,
            None if e.layer is None else e.layer.copy(),
            dict(e.meta),
        )
    )
    out.meta.update(
        original_nodes=e.n,
        original_lc_indices=idx,
        selection_digest=selection_digest(idx),
        event_key=event_key(e),
    )
    return out


# ----------------------------------------------------------------------------- split manifest


@dataclass
class SplitManifest:
    data_dir_name: str
    rule: str
    seed: int
    files: dict[str, list[dict]]  # split -> [{"path", "sha256", "size"}]
    version: int = MANIFEST_VERSION
    preprocessing_id: str = PREPROCESSING_ID
    note: str = ""

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def read(cls, path: str | Path) -> "SplitManifest":
        d = json.loads(Path(path).read_text())
        return cls(**d)

    def paths(self, data_dir: Path, split: str) -> list[Path]:
        return [data_dir / f["path"] for f in self.files[split]]

    def verify(self, data_dir: str | Path, hash_files: bool = True) -> dict:
        """Check every listed file exists (and matches its digest). Returns a report; raises on mismatch."""
        data_dir = Path(data_dir)
        problems = []
        all_paths = [f["path"] for s in self.files.values() for f in s]
        if len(set(all_paths)) != len(all_paths):
            problems.append("duplicate file across splits")
        for split, entries in self.files.items():
            for f in entries:
                p = data_dir / f["path"]
                if not p.is_file():
                    problems.append(f"missing {split}: {f['path']}")
                elif hash_files and sha256_file(p) != f["sha256"]:
                    problems.append(f"digest changed {split}: {f['path']}")
        if problems:
            raise MismatchError("; ".join(problems))
        return {"files": len(all_paths), "verified_hashes": hash_files}


def build_split_manifest(
    data_dir: str | Path,
    split_paths: dict[str, list[Path]],
    rule: str,
    seed: int,
    note: str = "",
) -> SplitManifest:
    data_dir = Path(data_dir)
    files = {
        s: [
            {
                "path": str(p.relative_to(data_dir)),
                "sha256": sha256_file(p),
                "size": p.stat().st_size,
            }
            for p in ps
        ]
        for s, ps in split_paths.items()
    }
    return SplitManifest(data_dir.name, rule, seed, files, note=note)


# ----------------------------------------------------------------------------- selection manifest


@dataclass
class SelectionManifest:
    """Fixed evaluation selections shared by every compared method: event_key -> indices."""

    split: str
    max_nodes: int
    seed: int
    entries: dict[str, dict] = field(
        default_factory=dict
    )  # key -> {"n", "indices", "selection_digest", "source_sha256"}
    version: int = MANIFEST_VERSION
    policy: str = "label-blind uniform subsample without replacement, sorted; sha256-seeded by (key, seed)"

    def add(self, e: Event, source_sha256: str | None = None) -> np.ndarray:
        key = event_key(e)
        idx = stable_selection(key, e.n, self.max_nodes, self.seed)
        self.entries[key] = {
            "n": e.n,
            "indices": idx.tolist(),
            "selection_digest": selection_digest(idx),
            "source_sha256": source_sha256 or e.meta.get("source_sha256"),
        }
        return idx

    def select(self, e: Event) -> Event:
        key = event_key(e)
        if key not in self.entries:
            raise MismatchError(f"event {key} not in selection manifest")
        ent = self.entries[key]
        if ent["n"] != e.n:
            raise MismatchError(
                f"event {key}: manifest expects {ent['n']} nodes, got {e.n}"
            )
        expected_hash, actual_hash = (
            ent.get("source_sha256"),
            e.meta.get("source_sha256"),
        )
        if expected_hash and actual_hash and expected_hash != actual_hash:
            raise MismatchError(
                f"event {key}: source SHA-256 differs from selection manifest"
            )
        return apply_selection(e, np.asarray(ent["indices"], dtype=np.int64))

    def digest(self) -> str:
        return sha256_text(
            json.dumps(
                {k: v["selection_digest"] for k, v in sorted(self.entries.items())}
            )
        )

    def write(self, path: str | Path) -> None:
        head = {
            "version": self.version,
            "split": self.split,
            "max_nodes": self.max_nodes,
            "seed": self.seed,
            "policy": self.policy,
            "n_events": len(self.entries),
            "manifest_digest": self.digest(),
        }
        with open(path, "w") as fh:
            fh.write(json.dumps(head) + "\n")
            for k, v in self.entries.items():
                fh.write(json.dumps({"event_key": k, **v}) + "\n")

    @classmethod
    def read(cls, path: str | Path) -> "SelectionManifest":
        with open(path) as fh:
            head = json.loads(fh.readline())
            m = cls(
                head["split"],
                head["max_nodes"],
                head["seed"],
                version=head["version"],
                policy=head["policy"],
            )
            for line in fh:
                row = json.loads(line)
                k = row.pop("event_key")
                if (
                    selection_digest(np.asarray(row["indices"], dtype=np.int64))
                    != row["selection_digest"]
                ):
                    raise MismatchError(
                        f"{path}: indices of {k} do not match their stored digest"
                    )
                m.entries[k] = row
        if m.digest() != head["manifest_digest"]:
            raise MismatchError(f"{path}: manifest digest does not match its entries")
        return m


def check_same_inputs(a: dict, b: dict, what: str = "prediction") -> None:
    """Reject comparing artifacts whose event key or evaluated indices differ."""
    for fld in ("event_key", "selection_digest"):
        if a.get(fld) != b.get(fld):
            raise MismatchError(
                f"{what}s differ in {fld}: {a.get(fld)} vs {b.get(fld)}"
            )
