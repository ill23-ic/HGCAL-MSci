import numpy as np
import torch

from hgcal_lab.readout.audit import audit, timing_scan
from hgcal_lab.readout.soft_clue import soft_clue


def _two_blobs(n_per=10, sep=10.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n_per, 2, generator=g, dtype=torch.float64) * 0.2
    b = torch.randn(n_per, 2, generator=g, dtype=torch.float64) * 0.2 + torch.tensor([sep, 0.0], dtype=torch.float64)
    return torch.cat([a, b])


def test_soft_clue_conserves_probability_and_separates_blobs():
    x = _two_blobs()
    w = torch.ones(x.shape[0], dtype=torch.float64)
    res = soft_clue(x, w, dc=1.0, rhoc=3.0)
    assert torch.allclose(res.root_prob.sum(1), torch.ones(20, dtype=torch.float64), atol=1e-8)
    C = res.coassignment
    # AUDIT FINDING: with near-degenerate densities inside a blob the relaxation only concentrates roots when
    # tie_break >> t_r (t_r=0.02, tie_break=0.2 gives ~0.74 mean; t_r=0.5, tie_break=0 gives ~0.10).
    assert C[:10, :10].mean() > 0.7 and C[:10, 10:].max() < 1e-3
    labels = res.hard_labels().numpy()
    assert len(set(labels[:10])) == 1 and len(set(labels[10:])) == 1 and labels[0] != labels[10]


def test_audit_harness_gradient_and_hard_agreement():
    x = _two_blobs()
    w = torch.ones(x.shape[0], dtype=torch.float64)
    fn = lambda xx, ww, tags=None: soft_clue(xx, ww, dc=1.0, rhoc=3.0, tags=tags)
    rep = audit(fn, x, w, dc=1.0, rhoc=3.0)
    assert rep["rows_sum_to_one"] < 1e-8 and rep["grad_finite"]
    assert rep["coassignment_in_unit_interval"] and rep["noise_in_unit_interval"]
    assert rep["fd_vs_autograd_rel_diff"] < 1e-3 or rep["fd_vs_autograd_abs_diff"] < 1e-6
    assert rep["soft_vs_hard_pair_agreement"] > 0.95
    assert rep["permutation_invariance_max_diff"] < 1e-8
    rows = timing_scan(fn, sizes=(32, 64))
    assert rows[1]["seconds"] >= 0 and rows[1]["dense_entries"] == 4096


def test_gradient_reaches_clue_parameters():
    x = _two_blobs()
    dc = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    rhoc = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    res = soft_clue(x, None, dc=dc, rhoc=rhoc)
    (res.coassignment.sum() + res.noise.sum()).backward()
    assert dc.grad is not None and torch.isfinite(dc.grad) and rhoc.grad is not None and torch.isfinite(rhoc.grad)
