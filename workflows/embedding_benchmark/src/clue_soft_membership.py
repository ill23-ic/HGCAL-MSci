"""Differentiable soft CLUE membership propagation (P3).

Surrogate of the native CLUE 2.14.0 forest whose hard limit
(tau, temperature -> 0) reproduces reference_clue labels exactly, for the
A6 fine-tuning loss arm. Per P3_PLAN.md: the hard order, candidates and
roots come from the DETACHED hard forest (clue_losses.hard_forest, native
tie rule: j beats i iff rho_j > rho_i or (rho_j == rho_i, rho_j > 0,
j > i)); only pairwise distances inside the soft expressions carry
gradients.

Construction per event (fixed LOSS_CLUE parameters, w = energy):
  rho~_i = w_i + .5 sum_{j != i} w_j sigmoid((dc - d_ij) / temperature)
  g_i    = sigmoid((rho~_i - rhoc) / (rhoc * temperature / dc))
           (sharpens with temperature; at T = dc/10 this is exactly the
           earlier fixed .1 * rhoc width)
  eff_i  = do + (dm - do) * g_i                    (soft effective radius)
  C_i    = {j outranks i, detached d_ij <= 1.5 * eff_i^hard}
  a_ij   = sigmoid((eff_i - d_ij) / temperature)   (in-window probability)
  q_i    = prod_{j in C_i} (1 - a_ij)              (root probability)
  P_ij   = (1 - q_i) a_ij exp(-d_ij/tau) / sum_{k in C_i} a_ik exp(-d_ik/tau)
  R      = (I - P)^{-1} diag(q)[:, S],  S = {q_r > root_floor} | hard roots
  m_ir   = R_ir g_r ;  noise_i = sum_r R_ir (1 - g_r) ;  leak = 1 - row sum

pi orders points by (rho desc, index desc), so every allowed parent
precedes its child and P is strictly lower triangular in pi order - one
torch.linalg.solve_triangular per event, no cycles by construction.

Memory: P and one dense distance buffer are N x N per event (at N = 4400,
~77 MB each in float32, ~155 MB in float64); accepted for N <= 4400.
dtype follows z_unit (float64 supported and required by the hard-limit
agreement tests).

Candidate membership and distances inside the soft terms use the
unit-sphere distance formula (sqrt(2 - 2 z_i.z_j)); the detached hard
forest keeps exact native float32 accumulation. Accepted for loss terms
only, never for readouts - as in clue_losses.
"""
import numpy as np
import torch
from torch.nn import functional as F

from clue_losses import LOSS_CLUE, distance_rows, hard_forest
from clue_reference import reference_clue, partitions_equal
from data import stable_seed
from metrics import partition_scores

DC = LOSS_CLUE['dc']
RHOC = LOSS_CLUE['rhoc']
DO = LOSS_CLUE['do']
DM = LOSS_CLUE['dm']
CANDIDATE_FACTOR = 1.5
NEG_INF = float('-inf')


def _pi_order(rho):
    """Permutation pi sorting by (rho desc, index desc); detached numpy."""
    rho_np = np.asarray(rho.detach().cpu().numpy(), dtype=np.float64)
    return np.lexsort((np.arange(len(rho_np)), rho_np))[::-1].copy()


def soft_membership(z_unit, energy, *, tau, temperature, forest=None,
                    backend='torch', root_floor=1e-4, chunk=1024):
    """Soft membership propagation for one event's known LCs.

    z_unit: (N, D) unit-norm embeddings (dtype selects float32/float64).
    energy: (N,) LC energies. tau: follower softmax scale; temperature:
    sigmoid scale. forest: optional precomputed detached hard_forest.
    Returns dict keys:
      m        (N, |S|) membership columns (differentiable)
      noise    (N,) noise mass
      roots    (|S|,) np.int64 original indices of the root columns
      q        (N,) root probabilities (differentiable)
      g        (N,) seed gates (differentiable)
      eff      (N,) soft effective radii (differentiable)
      P        (N, N) follower matrix in PI ORDER (differentiable)
      P_order  (N,) np.int64 permutation pi (pi[k] = index at rank k)
      R        (N, |S|) absorption matrix in ORIGINAL order
      leak     (N,) mass absorbed at dropped root columns (1 - row sums)
    """
    if forest is None:
        forest = hard_forest(z_unit.detach(), energy.detach(),
                             backend=backend, chunk=chunk)
    dtype = z_unit.dtype
    device = z_unit.device
    n = z_unit.shape[0]
    w = energy.detach().to(dtype)
    rho_hard = forest['rho_t'].detach().to(dtype)
    eff_hard = forest['eff_t'].detach().to(dtype)
    index = torch.arange(n, device=device)
    empty = dict(
        m=torch.zeros(n, 0, dtype=dtype, device=device),
        noise=torch.zeros(n, dtype=dtype, device=device),
        roots=np.zeros(0, dtype=np.int64),
        q=torch.ones(n, dtype=dtype, device=device),
        g=torch.zeros(n, dtype=dtype, device=device),
        eff=torch.full((n,), float(DO), dtype=dtype, device=device),
        P=torch.zeros(n, n, dtype=dtype, device=device),
        P_order=np.zeros(n, dtype=np.int64),
        R=torch.zeros(n, 0, dtype=dtype, device=device),
        leak=torch.zeros(n, dtype=dtype, device=device))
    if n == 0:
        return empty
    # Detached native outranking mask: higher[i, j] = j outranks i.
    higher = (rho_hard[None, :] > rho_hard[:, None]) | (
        (rho_hard[None, :] == rho_hard[:, None]) & (rho_hard[None, :] > 0)
        & (index[None, :] > index[:, None]))
    # Pass 1: differentiable soft density rho~ = w + .5 sum_{j != i} w_j
    # sigmoid((dc - d_ij) / T).
    rho_soft = w.clone()
    for start, dist in distance_rows(z_unit, chunk):
        rows = slice(start, start + dist.shape[0])
        near = torch.sigmoid((DC - dist) / temperature).masked_fill(
            index[None, :] == index[start:start + dist.shape[0], None],
            0.)
        rho_soft[rows] = rho_soft[rows] + .5 * (near * w[None, :]).sum(1)
    g = torch.sigmoid((rho_soft - RHOC) / (RHOC * temperature / DC))
    eff = DO + (DM - DO) * g
    # Pass 2: in-window probabilities, log root probabilities and the
    # dense follower matrix P (original order here).
    P = torch.zeros(n, n, dtype=dtype, device=device)
    log_q = torch.zeros(n, dtype=dtype, device=device)
    for start, dist in distance_rows(z_unit, chunk):
        rows = slice(start, start + dist.shape[0])
        cand = higher[rows] & (
            dist.detach() <= CANDIDATE_FACTOR * eff_hard[rows, None])
        log_a = F.logsigmoid((eff[rows, None] - dist) / temperature)
        log_q[rows] = (F.logsigmoid(
            (dist - eff[rows, None]) / temperature) * cand).sum(1)
        logits = (log_a - dist / tau).masked_fill(
            ~cand, torch.tensor(NEG_INF, dtype=dtype, device=device))
        lse = torch.logsumexp(logits, dim=1)
        lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
        P[rows] = (logits - lse[:, None]).exp()
    q = log_q.exp()
    P = (1. - q)[:, None] * P
    # Absorbing chain in pi order: P_pi strictly lower triangular.
    pi = _pi_order(rho_hard)
    pi_t = torch.as_tensor(pi, device=device)
    # Root columns: probable roots union the detached hard roots.
    hard_roots = np.flatnonzero(forest['parent'] < 0)
    roots = np.sort(np.union1d(
        np.flatnonzero(q.detach().cpu().numpy() > root_floor), hard_roots))
    if roots.size == 0:
        return dict(empty, q=q, g=g, eff=eff, P=P[pi_t][:, pi_t],
                    P_order=pi,
                    leak=torch.ones(n, dtype=dtype, device=device))
    P_pi = P[pi_t][:, pi_t]
    inv_pi = np.argsort(pi)
    # positions[c] = pi-position of roots[c] (pi is a permutation).
    positions = torch.as_tensor(inv_pi[roots], device=device)
    b = torch.zeros(n, len(roots), dtype=dtype, device=device)
    b[positions, torch.arange(len(roots), device=device)] = q[
        torch.as_tensor(roots, device=device)]
    R_pi = torch.linalg.solve_triangular(
        torch.eye(n, dtype=dtype, device=device) - P_pi, b,
        upper=False, unitriangular=True)
    R = R_pi[torch.as_tensor(inv_pi, device=device)]
    g_roots = g[torch.as_tensor(roots, device=device)]
    m = R * g_roots[None, :]
    noise = (R * (1. - g_roots)[None, :]).sum(1)
    leak = 1. - R.sum(1)
    return dict(m=m, noise=noise, roots=roots, q=q, g=g, eff=eff,
                P=P_pi, P_order=pi, R=R, leak=leak)


def hard_labels_from_membership(out):
    """np.int64 labels: argmax_r m_ir if max >= .5 else -1."""
    m = out['m'].detach().cpu().numpy()
    n = m.shape[0]
    if m.shape[1] == 0:
        return np.full(n, -1, dtype=np.int64)
    pick = m.argmax(axis=1)
    return np.where(m[np.arange(n), pick] >= .5, pick,
                    -1).astype(np.int64)


def _sample_pairs(labels_np, event_id, epoch, max_pairs):
    """Deterministic balanced pair indices over known LCs (label >= 0).

    Exhaustive enumeration + seeded subsampling when the known-LC count is
    small (<= 300); otherwise seeded rejection sampling of distinct (i, j)
    index pairs until max_pairs of each kind, capped at 100 * max_pairs
    attempts per call. Same stable_seed stream either way.
    """
    rng = np.random.default_rng(
        stable_seed(f'p3-pairs-{epoch}', 42, tuple(np.atleast_1d(
            event_id))))
    known = np.flatnonzero(labels_np >= 0)
    nk = len(known)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
             np.zeros(0, dtype=bool))
    if nk < 2:
        return empty
    if nk <= 300:
        ii, jj = np.triu_indices(nk, k=1)
        same = labels_np[known[ii]] == labels_np[known[jj]]
        chosen = []
        for mask in (same, ~same):
            pool = np.flatnonzero(mask)
            if len(pool) > max_pairs:
                pool = np.sort(rng.choice(pool, max_pairs, replace=False))
            chosen.append(pool)
        sel = np.concatenate(chosen)
        return known[ii][sel], known[jj][sel], same[sel]
    labels_k = labels_np[known]
    _, counts = np.unique(labels_k, return_counts=True)
    need = {True: max_pairs if (counts > 1).any() else 0,
            False: max_pairs if len(counts) > 1 else 0}
    pools = {True: [], False: []}
    seen = set()
    attempts = 0
    while (need[True] or need[False]) and attempts < 100 * max_pairs:
        attempts += 1
        a = int(rng.integers(nk))
        b = int(rng.integers(nk))
        if a == b:
            continue
        if a > b:
            a, b = b, a
        if (a, b) in seen:
            continue
        seen.add((a, b))
        cls = bool(labels_k[a] == labels_k[b])
        if need[cls]:
            pools[cls].append((a, b))
            need[cls] -= 1
    pairs = pools[True] + pools[False]
    if not pairs:
        return empty
    ii = np.array([p[0] for p in pairs])
    jj = np.array([p[1] for p in pairs])
    return known[ii], known[jj], labels_k[ii] == labels_k[jj]


def comembership_bce(m, labels, event_id, epoch, max_pairs=2048):
    """Balanced co-membership BCE on deterministic sampled pairs.

    C_ij = sum_r m_ir m_jr clamped to [1e-6, 1 - 1e-6]; target
    [y_i == y_j]. Up to max_pairs positive + max_pairs negative pairs
    per event, sampled with stable_seed('p3-pairs-{epoch}', 42, event_id).
    Returns a scalar tensor (differentiable zero when no pairs exist).
    """
    labels_np = np.asarray(
        labels.detach().cpu().numpy() if torch.is_tensor(labels)
        else labels)
    ii, jj, same = _sample_pairs(labels_np, event_id, epoch, max_pairs)
    if len(ii) == 0:
        return m.sum() * 0.
    ti = torch.as_tensor(ii, device=m.device)
    tj = torch.as_tensor(jj, device=m.device)
    co = (m[ti] * m[tj]).sum(-1).clamp(1e-6, 1. - 1e-6)
    y = torch.as_tensor(same, dtype=m.dtype, device=m.device)
    return -(y * co.log() + (1. - y) * (1. - co).log()).mean()


def energy_overlap_loss(m, labels, energy):
    """1 - mean_s sum_r O_rs^2 / (E_s * Ehat_r + 1e-12).

    O_rs = sum_{i in s} w_i m_ir; E_s = sum_{i in s} w_i;
    Ehat_r = sum_i w_i m_ir (all LCs, so noise mass is penalised).
    Zero iff a perfect partition with hard memberships and no noise;
    label-permutation invariant.
    """
    labels_t = labels if torch.is_tensor(labels) else torch.as_tensor(
        labels, device=m.device)
    w = energy.to(m.dtype)
    known = labels_t >= 0
    if not bool(known.any()):
        return m.sum() * 0.
    s_unique = torch.unique(labels_t[known])
    member = (labels_t[known, None] == s_unique[None, :]).to(m.dtype)
    weighted = w[known, None] * m[known]
    overlap = member.T @ weighted
    e_s = member.T @ w[known]
    e_hat = (w[:, None] * m).sum(0)
    term = (overlap * overlap
            / (e_s[:, None] * e_hat[None, :] + 1e-12)).sum(1)
    return 1. - term.mean()


def agreement_sweep(events, temperatures, *, backend='torch', chunk=1024):
    """Hard-agreement sweep rows for a temperature list.

    events: iterable of (z_np, w_np, truth_np) unit-norm points, energies
    and truth labels. For each T (tau = temperature = T) runs the float64
    hard limit and compares hard labels with reference_clue labels via
    partitions_equal, plus mean event ARI of the soft labels vs truth.
    Returns a list of row dicts {temperature, events, exact, fraction,
    mean_ari}.
    """
    rows = []
    prepared = []
    for z_np, w_np, truth in events:
        ref = reference_clue(z_np.astype(np.float32), np.asarray(w_np),
                             DC, RHOC, DO, DM)
        prepared.append((z_np, w_np, truth, ref))
    for temp in temperatures:
        exact = 0
        aris = []
        for z_np, w_np, truth, ref in prepared:
            z = torch.as_tensor(z_np, dtype=torch.float64)
            e = torch.as_tensor(w_np, dtype=torch.float64)
            out = soft_membership(z, e, tau=temp, temperature=temp,
                                  backend=backend, chunk=chunk)
            labels = hard_labels_from_membership(out)
            exact += int(partitions_equal(labels, ref['labels'])['equal'])
            ari = partition_scores(labels, np.asarray(truth))['ari']
            if ari is not None:
                aris.append(ari)
        rows.append(dict(temperature=temp, events=len(prepared),
                         exact=exact,
                         fraction=exact / max(1, len(prepared)),
                         mean_ari=float(np.mean(aris)) if aris else None))
    return rows
