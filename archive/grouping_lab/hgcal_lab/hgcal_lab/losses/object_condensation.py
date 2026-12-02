"""Object condensation (Kieseler 2020, arXiv:2002.03605) loss and readout, written from the paper.

Per node the network predicts a cluster-space coordinate x_i (any dimension) and a condensation
score beta_i in (0,1). Charge q_i = arctanh^2(beta_i) + q_min. For each truth object k the
condensation point alpha_k is the member with the largest charge. Eq. (4)-(7):
  attractive  V_k(x)  = ||x - x_alpha||^2 * q_alpha
  repulsive   V^_k(x) = max(0, 1 - ||x - x_alpha||) * q_alpha
  L_V   = 1/N sum_j q_j sum_k [ M_jk V_k(x_j) + (1 - M_jk) V^_k(x_j) ]
  L_beta = 1/K sum_k (1 - beta_alpha_k) + s_B * 1/N_B sum_{noise i} beta_i
Unknown labels (-1) are treated as noise (background) exactly as the paper's n_i = 1.
Readout (paper Sec. 3): take unassigned nodes with beta > t_beta in descending beta as condensation
points, assign every node within t_d in cluster space; leftovers are -1.
"""

from __future__ import annotations

import numpy as np
import torch


def oc_loss(
    x: torch.Tensor,
    beta: torch.Tensor,
    labels: torch.Tensor,
    *,
    q_min: float = 0.1,
    s_b: float = 1.0,
    eps: float = 1e-4,
) -> dict[str, torch.Tensor]:
    if x.ndim != 2 or beta.shape != (x.shape[0],) or labels.shape != (x.shape[0],):
        raise ValueError("x (N,D), beta (N,), labels (N,) required")
    beta = beta.clamp(eps, 1 - eps)
    q = torch.atanh(beta) ** 2 + q_min
    n = x.shape[0]
    noise = labels < 0
    objects = torch.unique(labels[~noise])
    zero = x.sum() * 0
    if objects.numel() == 0:
        l_beta = s_b * beta[noise].mean() if noise.any() else zero
        return {"loss": l_beta, "potential": zero, "beta": l_beta, "attractive": zero, "repulsive": zero}
    attractive = zero
    repulsive = zero
    beta_alpha = []
    for k in objects:
        members = labels == k
        q_members = torch.where(members, q, torch.full_like(q, -1.0))
        alpha = int(torch.argmax(q_members))
        d = torch.linalg.norm(x - x[alpha][None, :], dim=1)
        v_att = d**2 * q[alpha]
        v_rep = torch.clamp(1.0 - d, min=0.0) * q[alpha]
        attractive = attractive + (q * members.to(q.dtype) * v_att).sum()
        repulsive = repulsive + (q * (~members).to(q.dtype) * v_rep).sum()
        beta_alpha.append(beta[alpha])
    potential = (attractive + repulsive) / n
    l_beta = (1 - torch.stack(beta_alpha)).mean()
    if noise.any():
        l_beta = l_beta + s_b * beta[noise].mean()
    return {"loss": potential + l_beta, "potential": potential, "beta": l_beta,
            "attractive": attractive / n, "repulsive": repulsive / n}


def oc_readout(x: np.ndarray, beta: np.ndarray, *, t_beta: float = 0.1, t_d: float = 0.5) -> np.ndarray:
    """Hard assignment from predicted cluster coordinates and condensation scores (paper Sec. 3)."""
    x = np.asarray(x, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    n = len(beta)
    labels = np.full(n, -1, dtype=np.int64)
    order = np.argsort(-beta, kind="stable")
    next_id = 0
    for i in order:
        if beta[i] <= t_beta:
            break
        if labels[i] >= 0:
            continue
        d = np.linalg.norm(x - x[i], axis=1)
        pick = (d < t_d) & (labels < 0)
        pick[i] = True
        labels[pick] = next_id
        next_id += 1
    return labels
