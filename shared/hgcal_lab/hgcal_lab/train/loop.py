"""Minimal reproducible trainer: event-local batches, grad accumulation, seeds, metadata."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from ..data.contract import Event
from ..losses.object_condensation import oc_loss
from ..losses.supcon import supcon_loss
from ..models.dynamic_edgeconv import DynamicEdgeConvEncoder
from ..models.local_attention import LocalAttentionEncoder
from ..readout.soft_clue import soft_clue


@dataclass
class Config:
    encoder: str = "dec"          # dec | dec_static | attention
    objective: str = "supcon"     # supcon | supcon_softclue | oc
    embedding_dim: int = 8
    hidden: int = 64
    layers: int = 3
    k: int = 16
    heads: int = 4
    temperature: float = 0.1
    lambda_clue: float = 1.0
    clue_dc: float = 0.5
    clue_rhoc: float = 3.0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 2
    accumulation: int = 4
    max_nodes: int = 256
    seed: int = 42
    device: str = "cpu"
    force_soft_solve: bool = False   # historical behaviour: run soft CLUE even when lambda_clue == 0


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class OCWrapper(torch.nn.Module):
    """Object-condensation head on a unit-sphere encoder: coords = scale * z (learnable scale, init 3 so the
    repulsive hinge radius 1 is reachable), beta = sigmoid(linear(z)). Design choice of this lab, not the paper's."""

    def __init__(self, encoder: torch.nn.Module, embedding_dim: int):
        super().__init__()
        self.encoder = encoder
        self.log_scale = torch.nn.Parameter(torch.tensor(float(np.log(3.0))))
        self.beta_head = torch.nn.Linear(embedding_dim, 1)

    def forward(self, features, graph_xyz):
        z = self.encoder(features, graph_xyz)
        return z * self.log_scale.exp(), torch.sigmoid(self.beta_head(z)).squeeze(-1)


def build_encoder(cfg: Config) -> torch.nn.Module:
    enc = _build_backbone(cfg)
    return OCWrapper(enc, cfg.embedding_dim) if cfg.objective == "oc" else enc


def _build_backbone(cfg: Config) -> torch.nn.Module:
    if cfg.encoder in ("dec", "dec_static"):
        return DynamicEdgeConvEncoder(hidden=cfg.hidden, layers=cfg.layers, k=cfg.k, embedding_dim=cfg.embedding_dim,
                                      static_graph=cfg.encoder == "dec_static")
    if cfg.encoder == "attention":
        return LocalAttentionEncoder(hidden=cfg.hidden, layers=cfg.layers, heads=cfg.heads, k=cfg.k, embedding_dim=cfg.embedding_dim)
    raise ValueError(cfg.encoder)


def event_tensors(e: Event, device: str) -> dict:
    return {"features": torch.from_numpy(e.features()).to(device), "graph_xyz": torch.from_numpy(e.graph_coordinates()).to(device),
            "labels": torch.from_numpy(e.labels).to(device), "weights": torch.from_numpy(e.clue_weights()).to(device)}


def objective(model, batch: dict, cfg: Config) -> tuple[torch.Tensor, dict]:
    if cfg.objective == "oc":
        x, beta = model(batch["features"], batch["graph_xyz"])
        out = oc_loss(x, beta, batch["labels"])
        return out["loss"], {k: float(v.detach()) for k, v in out.items() if k != "loss"}
    z = model(batch["features"], batch["graph_xyz"])
    con = supcon_loss(z, batch["labels"], cfg.temperature)
    parts = {"contrastive": float(con.detach())}
    total = con
    if cfg.objective == "supcon_softclue" and (cfg.lambda_clue != 0 or cfg.force_soft_solve):
        res = soft_clue(z.double(), batch["weights"].double(), dc=cfg.clue_dc, rhoc=cfg.clue_rhoc)
        known = batch["labels"] >= 0
        same = (batch["labels"][:, None] == batch["labels"][None, :]) & known[:, None] & known[None, :]
        upper = torch.triu(torch.ones_like(same), 1)
        C = res.coassignment.clamp(1e-6, 1 - 1e-6)
        pos, neg = same & upper, (~same) & upper & known[:, None] & known[None, :]
        pair = torch.stack([(-C[pos].log()).mean() if pos.any() else C.sum() * 0,
                            (-torch.log1p(-C[neg])).mean() if neg.any() else C.sum() * 0]).mean()
        total = con + cfg.lambda_clue * pair.float()
        parts["clue_pair"] = float(pair.detach())
    elif cfg.objective == "supcon_softclue":
        parts["clue_pair"] = 0.0
        parts["soft_solve_skipped"] = 1.0
    return total, parts


def fit(cfg: Config, train: list[Event], val: list[Event], run_dir: str | Path) -> dict:
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    hist = run_dir / "history.jsonl"
    hist.unlink(missing_ok=True)
    model = build_encoder(cfg).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    history, best, t0 = [], None, time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train(); opt.zero_grad(); losses = []
        order = rng.permutation(len(train))
        for step, i in enumerate(order, 1):
            # resample the node cap each epoch, seeded per (seed, epoch, event) like the baseline
            sub_rng = np.random.default_rng((cfg.seed, epoch, int(i)))
            batch = event_tensors(train[i].subsample(cfg.max_nodes, sub_rng), cfg.device)
            loss, _ = objective(model, batch, cfg)
            (loss / cfg.accumulation).backward(); losses.append(float(loss.detach()))
            if step % cfg.accumulation == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
        sched.step()
        model.eval(); vlosses = []
        with torch.no_grad():
            for j, e in enumerate(val):
                # fixed subset per event across epochs (baseline: eval uses a fixed subsample)
                v_rng = np.random.default_rng((cfg.seed + 999_983, j))
                vloss, _ = objective(model, event_tensors(e.subsample(cfg.max_nodes, v_rng), cfg.device), cfg)
                vlosses.append(float(vloss))
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": float(np.mean(vlosses))}
        history.append(row)
        with hist.open("a") as fh:  # append-only: completed epochs survive an interruption
            fh.write(json.dumps(row) + "\n")
        if best is None or row["val_loss"] < best["val_loss"]:
            best = row; torch.save(model.state_dict(), run_dir / "best.pt")
    meta = {"config": asdict(cfg), "history": history, "best": best, "seconds": time.perf_counter() - t0,
            "torch": torch.__version__, "platform": platform.platform(),
            "n_params": sum(p.numel() for p in model.parameters())}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    return meta


def embed(model, e: Event, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        b = event_tensors(e, device)
        return model(b["features"], b["graph_xyz"]).cpu().numpy()


def embed_oc(model, e: Event, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        b = event_tensors(e, device)
        x, beta = model(b["features"], b["graph_xyz"])
        return x.cpu().numpy(), beta.cpu().numpy()
