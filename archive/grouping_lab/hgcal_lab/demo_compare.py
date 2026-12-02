#!/usr/bin/env python3
"""One-command SYNTHETIC demonstration of the comparison foundation (CPU, ~1 min).

Builds a synthetic LC-like fixture, freezes a shared node-selection manifest, trains a tiny
DynamicEdgeConv+SupCon encoder for a few epochs, exports the full evaluated set as a prediction
store, replays hard CLUE / Ward / kth-neighbour density on the SAME saved embeddings, adds the
geometry-only control and degenerate controls, and writes report.md + report.json.

Everything here is SYNTHETIC: no real LC data, no CLUEEEE code, no published-score claim.

    python demo_compare.py --out /tmp/hgcal_demo
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from hgcal_lab.data.manifest import SelectionManifest
from hgcal_lab.data.synthetic import make_dataset
from hgcal_lab.eval.compare import compare_report
from hgcal_lab.eval.predictions import PredictionStore, record_from_event, replay
from hgcal_lab.readout.clue import clue
from hgcal_lab.readout.density import density_readout
from hgcal_lab.readout.ward import ward_readout
from hgcal_lab.train.loop import Config, build_encoder, embed, fit

DATA_SOURCE = "SYNTHETIC fixture (hgcal_lab.data.synthetic.make_dataset); not real HGCAL layer clusters"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--max-nodes", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    torch.manual_seed(a.seed)

    train = make_dataset(a.n_train, seed=a.seed + 1)
    val = make_dataset(a.n_val, seed=a.seed + 2)
    sel = SelectionManifest(split="val", max_nodes=a.max_nodes, seed=a.seed)
    for e in val:
        sel.add(e)
    sel.write(a.out / "selection_val.jsonl")
    val_eval = [sel.select(e) for e in val]

    cfg = Config(encoder="dec", objective="supcon", epochs=a.epochs, k=8, embedding_dim=8, hidden=32, layers=2,
                 max_nodes=a.max_nodes, device="cpu", seed=a.seed)
    meta = fit(cfg, train, val, a.out / "dec")
    model = build_encoder(cfg)
    model.load_state_dict(torch.load(a.out / "dec" / "best.pt", map_location="cpu", weights_only=True)); model.eval()

    from hgcal_lab.data.manifest import sha256_file
    prov = {"checkpoint_sha256": sha256_file(a.out / "dec" / "best.pt"), "config": dict(cfg.__dict__), "code_sha256": "demo:not-hashed", "source": "hgcal_lab (this checkout)"}
    common = dict(split="val", data_source=DATA_SOURCE, selection_manifest_digest=sel.digest())
    stores = {}
    # (1) learned embeddings + hard CLUE, saved with embeddings so other readouts can be replayed
    st = PredictionStore.create(a.out / "predictions" / "dec_clue", model_id="dec", objective_id="supcon", readout_id="hard_clue",
                                readout_parameters={"dc": 0.3, "rhoc": 2}, provenance=prov, **common)
    for e in val_eval:
        z = embed(model, e, "cpu")
        st.add(record_from_event(e, "val", labels=clue(z, e.clue_weights(), dc=0.3, rhoc=2), embedding=z, readout_parameters={"dc": 0.3, "rhoc": 2}))
    stores["dec_clue"] = st.close()
    # (2)(3) replays on the SAME saved embeddings: no retraining, identities checked
    stores["dec_ward"] = replay(stores["dec_clue"], a.out / "predictions" / "dec_ward", lambda z, r: ward_readout(z, 1.0),
                                readout_id="ward", readout_parameters={"t": 1.0})
    stores["dec_density"] = replay(stores["dec_clue"], a.out / "predictions" / "dec_density",
                                   lambda z, r: density_readout(z, k=8, tau=0.1, t_beta=0.3, t_d=0.5),
                                   readout_id="cml_density_v2", readout_parameters={"k": 8, "tau": 0.1, "t_beta": 0.3, "t_d": 0.5})
    # (4) geometry-only control: hard CLUE on graph coordinates (NOT CLUE3D / TICL)
    g0 = PredictionStore.create(a.out / "predictions" / "g0_clue", model_id="g0_geometry", objective_id="none", readout_id="hard_clue",
                                readout_parameters={"dc": 0.3, "rhoc": 2}, coordinate_normalization="none", **common)
    for e in val_eval:
        g0.add(record_from_event(e, "val", labels=clue(e.graph_coordinates(), e.clue_weights(), dc=0.3, rhoc=2), readout_parameters={"dc": 0.3, "rhoc": 2}))
    stores["g0_clue"] = g0.close()

    rep = compare_report(stores, a.out / "report", title="SYNTHETIC comparison-foundation demo", data_source=DATA_SOURCE, reference="g0_clue", n_boot=300)
    (a.out / "demo_meta.json").write_text(json.dumps({"config": cfg.__dict__, "fit": {k: meta[k] for k in ("n_params", "best")},
                                                      "selection_digest": sel.digest(), "data_source": DATA_SOURCE}, indent=2, default=str))
    print(json.dumps({k: {m: round(v, 3) for m, v in rep["summary"][k].items() if m in ("ari", "pair_f1", "n_pred_groups", "n_true_groups")} for k in stores}, indent=1))
    print("report:", a.out / "report" / "report.md")


if __name__ == "__main__":
    main()
