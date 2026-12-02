import math

import numpy as np
import torch

from hgcal_lab.losses.supcon import supcon_loss
from hgcal_lab.models.dynamic_edgeconv import DynamicEdgeConvEncoder
from hgcal_lab.models.graph import knn_indices
from hgcal_lab.models.local_attention import LocalAttentionEncoder


def test_supcon_three_node_hand_calculation():
    # z0=(1,0), z1=(1,0), z2=(0,1); labels 0,0,1; tau=1.
    # anchor0: P={1}; den = exp(1)+exp(0); term = -log(e/(e+1))
    # anchor1: same. anchor2: no positives -> excluded. L = -log(e/(e+1)) = log(1+1/e) = 0.31326
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = torch.tensor([0, 0, 1])
    assert math.isclose(supcon_loss(z, y, 1.0).item(), math.log(1 + math.exp(-1)), rel_tol=1e-6)
    # unknown label excluded from denominator: adding a -1 node identical to z2 changes nothing
    z2 = torch.cat([z, torch.tensor([[0.0, 1.0]])]); y2 = torch.tensor([0, 0, 1, -1])
    assert math.isclose(supcon_loss(z2, y2, 1.0).item(), supcon_loss(z, y, 1.0).item(), rel_tol=1e-6)
    # 'provided' variant equals khosla when every anchor has exactly one positive and all anchors are valid?
    # anchor2 has no positive -> provided divides by n=3 instead of |V|=2 -> 2/3 of khosla.
    assert math.isclose(supcon_loss(z, y, 1.0, mode="provided").item(), 2 / 3 * math.log(1 + math.exp(-1)), rel_tol=1e-6)


def test_knn_excludes_self_and_clamps():
    x = torch.tensor([[0.0], [1.0], [3.0]])
    nbr = knn_indices(x, 5)
    assert nbr.shape == (3, 2) and nbr[0].tolist() == [1, 2]
    assert knn_indices(x[:1], 3).shape == (1, 0)


def _event(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(n, 4, generator=g)
    xyz = torch.randn(n, 3, generator=g)
    return f, xyz


def test_dynamic_edgeconv_recomputes_neighbours_and_is_permutation_equivariant():
    torch.manual_seed(0)
    model = DynamicEdgeConvEncoder(k=5, embedding_dim=8).eval()
    f, xyz = _event()
    z = model(f, xyz)
    assert z.shape == (40, 8) and torch.allclose(z.norm(dim=1), torch.ones(40), atol=1e-5)
    layers = model.last_neighbours
    assert len(layers) == 3
    # layer-2 graph is built from layer-1 outputs, so it differs from the input-space graph
    assert not torch.equal(layers[0], layers[1])
    perm = torch.randperm(40)
    zp = model(f[perm], xyz[perm])
    assert torch.allclose(zp, z[perm], atol=1e-4)
    static = DynamicEdgeConvEncoder(k=5, embedding_dim=8, static_graph=True).eval()
    static(f, xyz)
    assert all(torch.equal(static.last_neighbours[0], g) for g in static.last_neighbours)
    assert torch.equal(static.last_neighbours[0], knn_indices(xyz, 5))


def test_local_attention_equivariance_and_locality():
    torch.manual_seed(0)
    model = LocalAttentionEncoder(k=4, embedding_dim=8).eval()
    f, xyz = _event()
    z = model(f, xyz)
    perm = torch.randperm(40)
    assert torch.allclose(model(f[perm], xyz[perm]), z[perm], atol=1e-4)
    # locality: perturbing a far-away node's features must not change node 0's embedding
    d = torch.cdist(xyz[:1], xyz)[0]
    far = int(d.argmax())
    f2 = f.clone(); f2[far] += 5.0
    # node 0's neighbours and their neighbours (2-hop for 3 layers -> 3-hop) must exclude `far` for this to hold
    nbr = knn_indices(xyz, 4)
    hop = {0}
    for _ in range(3):
        hop |= {int(j) for i in list(hop) for j in nbr[i]}
    if far not in hop:
        assert torch.allclose(model(f2, xyz)[0], z[0], atol=1e-5)


def test_gradients_flow_to_all_parameters():
    torch.manual_seed(0)
    for model in (DynamicEdgeConvEncoder(k=5, embedding_dim=8), LocalAttentionEncoder(k=5, embedding_dim=8)):
        f, xyz = _event()
        y = torch.randint(0, 3, (40,))
        loss = supcon_loss(model(f, xyz), y, 0.1)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
