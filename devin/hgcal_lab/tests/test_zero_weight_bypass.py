import json

import numpy as np
import pytest
import torch

from hgcal_lab.data.synthetic import make_dataset
from hgcal_lab.train import loop
from hgcal_lab.train.loop import Config, build_encoder, event_tensors, objective


def _grads(cfg, seed=0):
    torch.manual_seed(seed)
    model = build_encoder(cfg)
    e = make_dataset(1, seed=1, points_per_layer=1)[0].subsample(48, np.random.default_rng(0))
    loss, parts = objective(model, event_tensors(e, "cpu"), cfg)
    loss.backward()
    return float(loss), parts, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def test_zero_weight_skips_solve_and_matches_old_path(monkeypatch):
    calls = []
    orig = loop.soft_clue
    monkeypatch.setattr(loop, "soft_clue", lambda *a, **k: calls.append(1) or orig(*a, **k))
    base = Config(encoder="dec", objective="supcon_softclue", lambda_clue=0.0, k=8, epochs=1)
    l_new, p_new, g_new = _grads(base)
    assert calls == [] and p_new.get("soft_solve_skipped") == 1.0
    l_old, p_old, g_old = _grads(Config(**{**base.__dict__, "force_soft_solve": True}))
    assert len(calls) == 1 and "soft_solve_skipped" not in p_old
    l_sc, _, g_sc = _grads(Config(**{**base.__dict__, "objective": "supcon"}))
    assert abs(l_new - l_old) < 1e-6 and abs(l_new - l_sc) < 1e-6
    assert torch.allclose(g_new, g_old, atol=1e-6, rtol=1e-5) and torch.allclose(g_new, g_sc, atol=1e-6, rtol=1e-5)
    # a non-zero weight still runs the solve and changes the gradient
    l_w, p_w, g_w = _grads(Config(**{**base.__dict__, "lambda_clue": 1.0}))
    assert len(calls) == 2 and "clue_pair" in p_w and not torch.allclose(g_w, g_new, atol=1e-6)


def test_make_configs_generates_only_factor_changes(tmp_path):
    import sys
    sys.path.insert(0, str(tmp_path.parents[0]))
    from pathlib import Path
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_configs", Path(__file__).parents[1] / "experiments" / "make_configs.py")
    mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)
    original = {"embedding_dim": 8, "contrastive_mode": "provided", "lambda_clue": 1.0, "lambda_noise": 0.1,
                "learnable_clue": False, "seed": 42, "epochs": 15, "tie_break": 0.0}   # SYNTHETIC stand-in, not Benedict's file
    (tmp_path / "config.json").write_text(json.dumps(original))
    m = mc.generate(tmp_path / "config.json", tmp_path / "out")
    assert m["cells"]["C-P1"]["identical_to_original"] and not m["cells"]["C-K0"]["identical_to_original"]
    k0 = json.loads((tmp_path / "out" / "config_C-K0.json").read_text())
    assert k0["contrastive_mode"] == "khosla" and k0["lambda_clue"] == 0.0 and k0["learnable_clue"] is False
    assert {k: v for k, v in k0.items() if k not in mc.FACTORS} == {k: v for k, v in original.items() if k not in mc.FACTORS}
    assert m["cells"]["C-K0"]["soft_solve_bypassed"] is False
    (tmp_path / "bad.json").write_text(json.dumps({"embedding_dim": 8}))
    with pytest.raises(KeyError, match="factor keys"):
        mc.generate(tmp_path / "bad.json", tmp_path / "out2")
