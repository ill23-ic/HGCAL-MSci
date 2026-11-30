"""Adapter BOUNDARY to the supplied CLUEEEE modules (Benedict's ``ticl_gnn.py`` / ``ticl_soft_clue.py``).

This file contains none of that code and never copies it. It loads the modules from an external,
configurable directory, checks their digests against the values recorded during the 2026-11-05 review,
and exposes a small interface. The interface is INFERRED from how the project's ``train.py`` wrapper
calls the modules (TrainConfig(**config), TICLGraphTransformer(cfg), model(features, graph_xyz),
model.clue(z, weights, tags=indices).hard_labels(), checkpoint["model"]); it has NOT been exercised
against the real modules from this cloud session (they are not available here). Status is therefore
``blocked_missing_source`` until Isaac runs the fixture command on a machine that holds them.

Saved artefacts of the completed original run (example_*.npz) CAN be imported: ``import_saved_examples``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np

from ..data.manifest import sha256_file
from ..eval.predictions import PredictionRecord, PredictionStore

# Digests recorded in DEVIN_HGCAL_REPRODUCTION_AND_RESEARCH_PLAN_2026-11-05.md (local/original + local/working copies).
RECORDED_SHA256 = {
    "ticl_gnn.py": "201f3216ac84fa65f1455b0313986cca82a76353dd708a5a158b33652e55efb6",
    "ticl_soft_clue.py": "e5f87d588b539f3a99de0bc66cf15c44be032f3d8a0e8a101aa26b6c1db080f5",
}


class BlockedError(RuntimeError):
    """The external artefact needed for this step is not available or does not match its recorded digest."""


@dataclass
class AdapterStatus:
    code_dir: str
    present: dict = field(default_factory=dict)       # file -> bool
    sha256: dict = field(default_factory=dict)        # file -> digest or None
    matches_recorded: dict = field(default_factory=dict)
    blocked_reasons: list = field(default_factory=list)

    @property
    def available(self) -> bool:
        return not self.blocked_reasons

    def as_dict(self) -> dict:
        return {**asdict(self), "available": self.available}


def check(code_dir: str | Path, expected: dict | None = RECORDED_SHA256) -> AdapterStatus:
    code_dir = Path(code_dir).expanduser()
    st = AdapterStatus(str(code_dir))
    files = list((expected or RECORDED_SHA256).keys())
    for f in files:
        p = code_dir / f
        st.present[f] = p.is_file()
        st.sha256[f] = sha256_file(p) if p.is_file() else None
        if not p.is_file():
            st.blocked_reasons.append(f"missing_source:{f}")
            st.matches_recorded[f] = None
        elif expected is not None:
            ok = st.sha256[f] == expected[f]
            st.matches_recorded[f] = ok
            if not ok:
                st.blocked_reasons.append(f"digest_mismatch:{f}")
    return st


def load_modules(code_dir: str | Path, expected: dict | None = RECORDED_SHA256) -> types.ModuleType:
    """Import ``ticl_gnn`` from ``code_dir`` after the digest check (``expected=None`` skips it, loudly recorded)."""
    st = check(code_dir, expected)
    if not st.available:
        raise BlockedError(f"CLUEEEE modules not usable from {code_dir}: {st.blocked_reasons}")
    code_dir = Path(code_dir).expanduser()
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))   # ticl_gnn imports ticl_soft_clue as a sibling
    spec = importlib.util.spec_from_file_location("ticl_gnn", code_dir / "ticl_gnn.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ticl_gnn"] = mod
    spec.loader.exec_module(mod)
    return mod


class CLUEEEEModel:
    """Original model behind the inferred interface. Nothing here alters the supplied code."""

    def __init__(self, g: types.ModuleType, config: dict, checkpoint: str | Path | None = None, device: str = "cpu"):
        import torch
        self.g, self.device = g, device
        self.cfg = g.TrainConfig(**config)
        self.model = g.TICLGraphTransformer(self.cfg).to(device)
        self.checkpoint_sha256 = None
        if checkpoint is not None:
            ck = torch.load(Path(checkpoint), map_location=device, weights_only=True)
            self.model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck, strict=True)
            self.checkpoint_sha256 = sha256_file(checkpoint)
        self.model.eval()

    def embed(self, features: np.ndarray, graph_xyz: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            z = self.model(torch.as_tensor(features, device=self.device), torch.as_tensor(graph_xyz, device=self.device))
        return z.cpu().numpy()

    def native_labels(self, z: np.ndarray, weights: np.ndarray, tags: np.ndarray) -> np.ndarray:
        """The original soft-CLUE hard assignment (model.clue(...).hard_labels()), as train.py uses it."""
        import torch
        with torch.no_grad():
            soft = self.model.clue(torch.as_tensor(z, device=self.device), torch.as_tensor(weights, device=self.device),
                                   tags=torch.as_tensor(tags, device=self.device))
            return soft.hard_labels().cpu().numpy()


EXAMPLE_KEYS = ("event_key", "event_id", "original_nodes", "cluster_indices", "xyz", "E", "gen_idx", "embeddings",
                "predicted_labels")


def import_saved_examples(run_dir: str | Path, out_dir: str | Path, *, split: str = "val", data_source: str,
                          model_id: str = "clueeee_transformer_softclue(original run)", overwrite: bool = False) -> PredictionStore:
    """Import the runner's example_*.npz exports into a PredictionStore (identities = saved cluster_indices).

    These are the four illustrative events the runner saves, not a full-validation archive; the store's
    index records that. ``data_source`` must name the run directory / provenance.
    """
    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("example_*.npz"))
    if not files:
        raise BlockedError(f"no example_*.npz in {run_dir}")
    env = run_dir / "environment.json"
    extra = {"imported_files": [f.name for f in files], "note": "illustrative exports only, not full validation"}
    ck_digest = None
    if env.is_file():
        extra["environment"] = json.loads(env.read_text())
    if (run_dir / "best.pt").is_file():
        ck_digest = sha256_file(run_dir / "best.pt")
    store = PredictionStore.create(out_dir, model_id=model_id, objective_id="provided+softclue(lambda_clue=1)",
                                   readout_id="original_soft_clue_argmax", split=split, data_source=data_source,
                                   readout_parameters={"source": "model.clue(...).hard_labels() as saved"},
                                   checkpoint_sha256=ck_digest, extra=extra, overwrite=overwrite)
    for f in files:
        d = np.load(f, allow_pickle=False)
        missing = [k for k in EXAMPLE_KEYS if k not in d]
        if missing:
            raise BlockedError(f"{f}: missing arrays {missing}")
        idx = d["cluster_indices"].astype(np.int64)
        store.add(PredictionRecord(str(d["event_key"]), split, idx, d["gen_idx"], d["E"], labels=d["predicted_labels"],
                                   embedding=d["embeddings"], scores=d["noise"] if "noise" in d else None,
                                   original_nodes=int(d["original_nodes"]),
                                   readout_parameters={"file": f.name, "event_id": [int(v) for v in d["event_id"]]}))
    return store.close()
