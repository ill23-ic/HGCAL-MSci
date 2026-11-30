"""Hand-derived checks of the object-condensation loss and readout."""
import math

import numpy as np
import torch

from hgcal_lab.losses.object_condensation import oc_loss, oc_readout


def test_oc_loss_two_node_hand_value():
    # One object {0,1}, no noise. beta=(0.5, 0.2), q_min=0.1 -> q = atanh^2(b)+0.1
    b0, b1 = 0.5, 0.2
    q0, q1 = math.atanh(b0) ** 2 + 0.1, math.atanh(b1) ** 2 + 0.1  # alpha = node 0 (larger q)
    x = torch.tensor([[0.0, 0.0], [0.3, 0.4]])  # distance 0.5
    out = oc_loss(x, torch.tensor([b0, b1]), torch.tensor([0, 0]), q_min=0.1)
    # L_V = 1/N * sum_j q_j * M_j0 * d_j^2 * q_alpha = (q0*0 + q1*0.25*q0)/2
    assert math.isclose(float(out["potential"]), q1 * 0.25 * q0 / 2, rel_tol=1e-5)
    assert math.isclose(float(out["beta"]), 1 - b0, rel_tol=1e-6)
    assert math.isclose(float(out["loss"]), float(out["potential"] + out["beta"]), rel_tol=1e-6)


def test_oc_repulsive_hinge_and_noise_term():
    # Two objects at distance 0.6 apart (hinge active: 1-0.6=0.4), plus one noise node.
    x = torch.tensor([[0.0, 0.0], [0.6, 0.0], [5.0, 5.0]])
    beta = torch.tensor([0.9, 0.9, 0.3])
    out = oc_loss(x, beta, torch.tensor([0, 1, -1]), q_min=0.1, s_b=2.0)
    q = math.atanh(0.9) ** 2 + 0.1
    qn = math.atanh(0.3) ** 2 + 0.1
    # repulsive: node1 vs alpha0 and node0 vs alpha1: 2 * q * 0.4 * q ; noise node is far (hinge 0)
    assert math.isclose(float(out["repulsive"]), 2 * q * 0.4 * q / 3, rel_tol=1e-5)
    assert math.isclose(float(out["attractive"]), 0.0, abs_tol=1e-7)
    assert math.isclose(float(out["beta"]), (1 - 0.9) + 2.0 * 0.3, rel_tol=1e-6)
    del qn


def test_oc_loss_gradients_finite_and_permutation_invariant():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(30, 4, generator=g).requires_grad_(True)
    beta = torch.rand(30, generator=g).requires_grad_(True)
    labels = torch.tensor([0] * 10 + [1] * 10 + [2] * 7 + [-1] * 3)
    out = oc_loss(x, beta, labels)
    out["loss"].backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(beta.grad).all()
    perm = torch.randperm(30, generator=g)
    out_p = oc_loss(x.detach()[perm], beta.detach()[perm], labels[perm])
    assert torch.allclose(out["loss"].detach(), out_p["loss"], rtol=1e-5)


def test_oc_readout_two_blobs_and_leftover():
    x = np.array([[0, 0], [0.1, 0], [0, 0.1], [3, 3], [3.1, 3], [10, 10]], dtype=float)
    beta = np.array([0.9, 0.2, 0.2, 0.8, 0.2, 0.05])
    labels = oc_readout(x, beta, t_beta=0.1, t_d=0.5)
    assert labels.tolist() == [0, 0, 0, 1, 1, -1]
