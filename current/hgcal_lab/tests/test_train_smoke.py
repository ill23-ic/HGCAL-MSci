import json

import numpy as np
import pytest
import torch

from hgcal_lab.data.synthetic import make_dataset
from hgcal_lab.train.loop import Config, build_encoder, embed, embed_oc, fit


@pytest.mark.parametrize("encoder,objective", [("dec", "supcon"), ("dec_static", "supcon"), ("attention", "supcon"), ("dec", "supcon_softclue"), ("dec", "oc")])
def test_smoke_training_runs_and_is_reproducible(tmp_path, encoder, objective):
    train = make_dataset(6, seed=1, points_per_layer=1)
    val = make_dataset(2, seed=2, points_per_layer=1)
    cfg = Config(encoder=encoder, objective=objective, epochs=2, max_nodes=64, k=8)
    meta = fit(cfg, train, val, tmp_path / "a")
    assert len(meta["history"]) == 2 and np.isfinite(meta["best"]["val_loss"])
    assert (tmp_path / "a" / "best.pt").exists() and json.loads((tmp_path / "a" / "run.json").read_text())["n_params"] > 0
    meta2 = fit(cfg, train, val, tmp_path / "b")
    for a, b in zip(meta["history"], meta2["history"]):  # same seed -> same trajectory up to CPU float nondeterminism
        assert np.isclose(a["train_loss"], b["train_loss"], rtol=1e-4) and np.isclose(a["val_loss"], b["val_loss"], rtol=1e-4)
    model = build_encoder(cfg); model.load_state_dict(torch.load(tmp_path / "a" / "best.pt"))
    if objective == "oc":
        x, beta = embed_oc(model, val[0])
        assert x.shape == (val[0].n, cfg.embedding_dim) and beta.shape == (val[0].n,) and (0 < beta).all() and (beta < 1).all()
    else:
        z = embed(model, val[0])
        assert z.shape == (val[0].n, cfg.embedding_dim) and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
