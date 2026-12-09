"""Differentiable CLUE-aware loss terms for the P2 fine-tuning arms.

Every term operates on one event's known-truth LCs (label >= 0; unknown LCs
are dropped by the caller) and returns a scalar tensor. The hard CLUE forest
(rho, nearest-higher parent, seeds, roots, effective distances) is computed
on detached unit embeddings with native 2.14.0 semantics at the frozen
LOSS_CLUE setting; only the pairwise distances inside the loss expressions
carry gradients.

Term path constraint: after the forest, everything stays on the model device
in chunked dense tensors - no per-row Python loops and no host-side N x N
NumPy work per training event. Candidate membership is evaluated with the
unit-sphere distance formula (sqrt(2 - 2 z_i.z_j)); the detached hard forest
itself keeps the exact float32 sequential per-dim accumulation of
reference_clue, so rho values and parents may differ infinitesimally from a
candidate boundary evaluated the other way. That approximation is accepted
for loss terms only (never for readouts): parents/seeds still come from the
exact-semantics forest.

Forest backends: 'torch' (default) mirrors reference_clue semantics on the
model device and returns device tensors; 'reference' runs the NumPy mirror
and moves the result to the device. Native rho tile sums cannot be
reproduced exactly; equality is verified in tests on near-tie-free inputs.

candidate_set / fallback_targets / _candidate_masks remain as NumPy oracles
for tests only; the training path never calls them.
"""
import numpy as np
import torch
from torch.nn import functional as F

from clue_diagnostics import primary_roots
from clue_reference import (FLAT, distance_chunks, labels_from_forest,
                            reference_clue, terminals)

LOSS_CLUE = dict(dc=.08, rhoc=.5, do=.56, dm=.24)
LOSS_KERNEL = FLAT
FOLLOWER_TAU = .02
FOLLOWER_FALLBACK = .8
CANDIDATE_FACTOR = 1.5
MINING_REPEL = 1.2
MINING_ATTRACT = .8
SPHERE_SPEC = dict(name='sphere_discriminative', temperature=.1, delta_v=.04,
                   delta_d=.16, reg_weight=1e-3, energy_weighted=True)

ARMS = {
    'A0': dict(note='continued SupCon control', terms=()),
    'A1': dict(note='sphere_discriminative margin objective',
               terms=(), objective=SPHERE_SPEC),
    'A2': dict(note='supcon + contamination',
               terms=(('contamination', 1.),)),
    'A3': dict(note='supcon + follower', terms=(('follower', 1.),)),
    'A4': dict(note='supcon + follower + 0.5 seed',
               terms=(('follower', 1.), ('seed', .5))),
    'A5': dict(note='supcon + mining', terms=(('mining', 1.),)),
}


def distance_rows(z_unit, chunk=1024):
    """Yield (start, differentiable pairwise-distance chunk) for unit rows."""
    n = z_unit.shape[0]
    for start in range(0, n, chunk):
        d2 = (2. - 2. * z_unit[start:start + chunk] @ z_unit.T)
        yield start, (d2.clamp(min=0.) + 1e-12).sqrt()


def pair_distance(z_unit, idx_i, idx_j):
    """Differentiable distance for detached index pairs."""
    d2 = (2. - 2. * (z_unit[idx_i] * z_unit[idx_j]).sum(-1))
    return (d2.clamp(min=0.) + 1e-12).sqrt()


def _torch_distance_chunks(pts, chunk):
    """float32 sequential per-dim accumulation, as distance_chunks."""
    n, ndim = pts.shape
    for start in range(0, n, chunk):
        diff = pts[start:start + chunk, None, :] - pts[None, :, :]
        d2 = torch.zeros(diff.shape[:2], dtype=torch.float32,
                         device=pts.device)
        for k in range(ndim):
            d2 += diff[..., k] * diff[..., k]
        yield start, d2.sqrt()


def _torch_forest(pts, weights, chunk):
    """Torch mirror of reference_clue flat-kernel semantics; device tensors."""
    n = len(pts)
    device = pts.device
    if n == 0:
        empty = dict(rho=torch.zeros(0, dtype=torch.float64, device=device),
                     delta=torch.zeros(0, device=device),
                     parent=torch.full((0,), -1, device=device),
                     eff=torch.zeros(0, device=device),
                     is_seed=torch.zeros(0, dtype=torch.bool, device=device),
                     is_rejected_root=torch.zeros(0, dtype=torch.bool,
                                                  device=device),
                     root=torch.full((0,), -1, device=device),
                     labels=torch.full((0,), -1, device=device))
        return empty
    dc32 = torch.tensor(np.float32(LOSS_CLUE['dc']), device=device)
    w = weights.to(torch.float64)
    rho = torch.zeros(n, dtype=torch.float64, device=device)
    index = torch.arange(n, device=device)
    for start, dist in _torch_distance_chunks(pts, chunk):
        ball = dist <= dc32
        rows = slice(start, start + dist.shape[0])
        rho[rows] = .5 * w[rows] + .5 * (ball.to(torch.float64) @ w)
    eff = torch.where(
        rho >= LOSS_CLUE['rhoc'],
        torch.tensor(np.float32(LOSS_CLUE['dm']), device=device),
        torch.tensor(np.float32(LOSS_CLUE['do']), device=device))
    rev = torch.argsort(rho.flip(0), descending=True, stable=True)
    order = (n - 1) - rev
    nh = torch.full((n,), -1, dtype=torch.long, device=device)
    delta = torch.full((n,), torch.inf, dtype=torch.float32, device=device)
    for start, dist in _torch_distance_chunks(pts, chunk):
        rows = index[start:start + dist.shape[0]]
        same = rho[None, :] == rho[rows, None]
        cand = (rho[None, :] > rho[rows, None]) | (
            same & (rho[None, :] > 0) & (index[None, :] > rows[:, None]))
        cand &= dist <= eff[rows, None]
        masked = torch.where(cand, dist,
                             torch.tensor(torch.inf, device=device))
        dmin = masked.min(dim=1).values
        has = torch.isfinite(dmin)
        tie = cand & (dist == dmin[:, None])
        pick = order[tie[:, order].to(torch.int32).argmax(dim=1)]
        nh[rows] = torch.where(has, pick, -1)
        delta[rows] = dmin
    # O(N) host ops for terminals/labels are allowed.
    parent_np = nh.cpu().numpy()
    is_seed = (nh < 0) & (rho >= LOSS_CLUE['rhoc'])
    root_np = terminals(parent_np)
    labels_np = labels_from_forest(parent_np, is_seed.cpu().numpy())
    return dict(rho=rho, delta=delta, parent=nh, eff=eff,
                is_seed=is_seed,
                is_rejected_root=(nh < 0) & ~is_seed,
                root=torch.as_tensor(root_np, device=device),
                labels=torch.as_tensor(labels_np, device=device))


def hard_forest(z_unit, energy, backend='torch', chunk=512):
    """Detached native-semantics CLUE forest for one event.

    Returns numpy arrays (rho, delta, parent, is_seed, is_rejected_root,
    root, labels, eff, points, weights - test/diagnostic oracles) plus
    device tensors rho_t, eff_t, parent_t, is_seed_t, root_t, labels_t used
    by the loss terms.
    """
    device = z_unit.device
    pts = np.ascontiguousarray(z_unit.detach().float().cpu().numpy(),
                               dtype=np.float32)
    weights = np.asarray(energy.detach().float().cpu().numpy(),
                         dtype=np.float64)
    if backend == 'reference':
        res = reference_clue(pts, weights, LOSS_CLUE['dc'], LOSS_CLUE['rhoc'],
                             LOSS_CLUE['do'], LOSS_CLUE['dm'], chunk=chunk,
                             kernel=LOSS_KERNEL)
        rho_np, parent_np = res['rho'], res['parent']
        root_np, labels_np = res['root'], res['labels']
        eff_ref = np.where(rho_np >= LOSS_CLUE['rhoc'],
                           np.float32(LOSS_CLUE['dm']),
                           np.float32(LOSS_CLUE['do'])).astype(np.float32)
        tensors = dict(
            rho=torch.as_tensor(res['rho'], device=device),
            delta=torch.as_tensor(res['delta'], device=device),
            eff=torch.as_tensor(eff_ref, device=device),
            parent=torch.as_tensor(parent_np, device=device),
            is_seed=torch.as_tensor(res['is_seed'], device=device),
            is_rejected_root=torch.as_tensor(res['is_rejected_root'],
                                             device=device),
            root=torch.as_tensor(root_np, device=device),
            labels=torch.as_tensor(labels_np, device=device))
    elif backend == 'torch':
        res_t = _torch_forest(z_unit.detach().float(),
                              energy.detach().float().to(device), chunk)
        tensors = res_t
        rho_np = res_t['rho'].cpu().numpy()
        parent_np = res_t['parent'].cpu().numpy()
        root_np = res_t['root'].cpu().numpy()
        labels_np = res_t['labels'].cpu().numpy()
        res = dict(rho=rho_np, delta=res_t['delta'].cpu().numpy(),
                   parent=parent_np,
                   is_seed=res_t['is_seed'].cpu().numpy(),
                   is_rejected_root=res_t['is_rejected_root'].cpu().numpy(),
                   root=root_np, labels=labels_np)
    else:
        raise ValueError(f'Unknown forest backend {backend!r}')
    eff_np = np.where(rho_np >= LOSS_CLUE['rhoc'],
                      np.float32(LOSS_CLUE['dm']),
                      np.float32(LOSS_CLUE['do'])).astype(np.float32)
    return dict(rho=rho_np, delta=np.asarray(res['delta']),
                parent=parent_np, is_seed=np.asarray(res['is_seed']),
                is_rejected_root=np.asarray(res['is_rejected_root']),
                root=root_np, labels=labels_np, eff=eff_np, points=pts,
                weights=weights,
                rho_t=tensors['rho'], delta_t=tensors['delta'],
                parent_t=tensors['parent'], eff_t=tensors['eff'],
                is_seed_t=tensors['is_seed'], root_t=tensors['root'],
                labels_t=tensors['labels'])


# --- NumPy oracles (tests only; never used by the training path) ---------

def _higher_mask(rho):
    """j beats i under the native tie rule (higher rho, or tie + higher index)."""
    index = np.arange(len(rho))
    same = rho[None, :] == rho[:, None]
    return (rho[None, :] > rho[:, None]) | (
        same & (rho[None, :] > 0) & (index[None, :] > index[:, None]))


def candidate_set(forest, factor=CANDIDATE_FACTOR, chunk=512):
    """Oracle C_i: higher-density candidates within factor * eff_i."""
    rho = forest['rho']
    index = np.arange(len(rho))
    higher = _higher_mask(rho)
    cand = []
    for start, dist in distance_chunks(forest['points'], chunk):
        rows = index[start:start + dist.shape[0]]
        ok = higher[rows] & (dist <= factor * forest['eff'][rows, None])
        for r in range(dist.shape[0]):
            cand.append(np.flatnonzero(ok[r]))
    return cand


def fallback_targets(forest, labels, chunk=512):
    """Oracle nearest same-truth higher-density LC per node, -1 none."""
    labels = np.asarray(labels)
    n = len(labels)
    target = _higher_mask(forest['rho']) & (labels[None, :] == labels[:, None])
    jstar = np.full(n, -1)
    for start, dist in distance_chunks(forest['points'], chunk):
        rows = slice(start, start + dist.shape[0])
        masked = np.where(target[rows], dist, np.inf)
        has = np.isfinite(masked.min(axis=1))
        jstar[rows] = np.where(has, masked.argmin(axis=1), -1)
    return jstar


def _candidate_masks(candidates, labels_np):
    """Oracle (n,n) bool masks: all candidates, and same-truth candidates."""
    n = len(candidates)
    cand = np.zeros((n, n), dtype=bool)
    same = np.zeros((n, n), dtype=bool)
    for i, members in enumerate(candidates):
        cand[i, members] = True
        same[i, members[labels_np[members] == labels_np[i]]] = True
    return cand, same


# --- Device-resident term path -------------------------------------------

def _chunk_candidates(dist_det, rows, index, rho, eff, same_labels):
    """Device candidate masks for one detached distance chunk.

    dist_det is the (rows x n) detached unit-sphere distance chunk. Returns
    cand (higher-rho native-tie candidates within 1.5*eff_i), same_cand
    (cand & same truth) and jstar (masked argmin of d over higher &
    same-label, -1 when none).
    """
    r = rows[:, None]
    same_rho = rho[None, :] == rho[r]
    higher = (rho[None, :] > rho[r]) | (
        same_rho & (rho[None, :] > 0) & (index[None, :] > r))
    cand = higher & (dist_det <= CANDIDATE_FACTOR * eff[r])
    same_cand = cand & same_labels[rows]
    target = higher & same_labels[rows]
    masked = dist_det.masked_fill(~target, torch.inf)
    dmin = masked.min(dim=1).values
    jstar = torch.where(torch.isfinite(dmin), masked.argmin(dim=1),
                        torch.full_like(rows, -1))
    return cand, same_cand, jstar


def materialise_masks(z_unit, forest, labels, chunk=1024):
    """Full (n,n) cand/same_cand masks and (n,) jstar - test oracle check."""
    n = z_unit.shape[0]
    device = z_unit.device
    index = torch.arange(n, device=device)
    same_labels = labels[:, None] == labels[None, :]
    cands, sames, jstars = [], [], []
    for start, dist in distance_rows(z_unit, chunk):
        rows = index[start:start + dist.shape[0]]
        cand, same_cand, jstar = _chunk_candidates(
            dist.detach(), rows, index, forest['rho_t'], forest['eff_t'],
            same_labels)
        cands.append(cand)
        sames.append(same_cand)
        jstars.append(jstar)
    return torch.cat(cands), torch.cat(sames), torch.cat(jstars)


def contamination_term(z_unit, labels, energy, chunk=1024):
    """Cross-truth kernel-weighted density fraction, mean over LCs."""
    n = z_unit.shape[0]
    if n == 0:
        return z_unit.sum() * 0.
    dc = LOSS_CLUE['dc']
    temperature = dc / 10.
    same = labels[:, None] == labels[None, :]
    e = energy.float()
    rho_plus, rho_minus = [], []
    index = torch.arange(n, device=z_unit.device)
    for start, dist in distance_rows(z_unit, chunk):
        rows = slice(start, start + dist.shape[0])
        self_mask = torch.zeros(dist.shape, dtype=torch.bool,
                                device=z_unit.device)
        self_mask[torch.arange(dist.shape[0], device=z_unit.device),
                  index[rows]] = True
        k = torch.sigmoid((dc - dist) / temperature).masked_fill(
            self_mask, 0.)
        rho_plus.append((k * same[rows] * e[None, :]).sum(1))
        rho_minus.append((k * ~same[rows] * e[None, :]).sum(1))
    rho_plus, rho_minus = torch.cat(rho_plus), torch.cat(rho_minus)
    return (rho_minus / (rho_plus + rho_minus + 1e-6)).mean()


def follower_seed_pass(z_unit, labels, energy, forest, names, chunk=1024):
    """One chunked device-distance pass producing follower and/or seed.

    shares the N x N distance evaluation between both terms (A4); per chunk
    it builds the detached candidate masks, the follower softmax, the seed
    kernel-density and the seed reachability sums.
    """
    n = z_unit.shape[0]
    names = set(names)
    if n == 0:
        return {name: z_unit.sum() * 0. for name in names}
    device = z_unit.device
    tau = FOLLOWER_TAU
    dc, rhoc = LOSS_CLUE['dc'], LOSS_CLUE['rhoc']
    temperature = dc / 10.
    rho, eff = forest['rho_t'], forest['eff_t']
    index = torch.arange(n, device=device)
    same_labels = labels[:, None] == labels[None, :]
    e = energy.float()
    neg_inf = torch.tensor(float('-inf'), device=device)
    fl_parts, rho_parts, logq_parts = [], [], []
    for start, dist in distance_rows(z_unit, chunk):
        rows = index[start:start + dist.shape[0]]
        count = dist.shape[0]
        det = dist.detach()
        cand, same_cand, jstar = _chunk_candidates(
            det, rows, index, rho, eff, same_labels)
        if 'follower' in names:
            logits = -dist / tau
            total = torch.logsumexp(
                logits.masked_fill(~cand, neg_inf), dim=1)
            same_sum = torch.logsumexp(
                logits.masked_fill(~same_cand, neg_inf), dim=1)
            has_same = same_cand.any(dim=1)
            has_fallback = (~has_same) & (jstar >= 0)
            part = torch.where(has_same, total - same_sum,
                               z_unit.new_zeros(count))
            if has_fallback.any():
                cols = jstar.clamp(min=0)
                d_fb = dist[torch.arange(count, device=device), cols]
                part = torch.where(
                    has_fallback,
                    F.relu(d_fb - FOLLOWER_FALLBACK * eff[rows]).square(),
                    part)
            fl_parts.append(part)
        if 'seed' in names:
            self_mask = torch.zeros(det.shape, dtype=torch.bool,
                                    device=device)
            self_mask[torch.arange(count, device=device), rows] = True
            k = torch.sigmoid((dc - dist) / temperature).masked_fill(
                self_mask, 0.)
            rho_parts.append(.5 * (k * e[None, :]).sum(1))
            logq_parts.append(
                (F.logsigmoid((dist - eff[rows, None]) / temperature)
                 .masked_fill(~cand, 0.)).sum(1))
    out = {}
    if 'follower' in names:
        out['follower'] = torch.cat(fl_parts).mean()
    if 'seed' in names:
        rho_soft = e + torch.cat(rho_parts)
        logq = torch.cat(logq_parts)
        g = torch.sigmoid((rho_soft - rhoc) / (.1 * rhoc))
        s = g * torch.exp(logq)
        unique = torch.unique(labels)
        balance = torch.stack([(s[labels == u].sum() - 1.).square()
                               for u in unique]).mean()
        out['seed'] = balance + .1 * (s * (1 - s)).mean()
    return out


def mining_term(z_unit, labels, energy, forest):
    """Repel cross-truth parent links; attract non-primary seeds to primary."""
    n = z_unit.shape[0]
    if n == 0:
        return z_unit.sum() * 0.
    device = z_unit.device
    labels_np = labels.detach().cpu().numpy()
    energy_np = energy.detach().float().cpu().numpy()
    parent = forest['parent']
    eff = torch.as_tensor(forest['eff'], device=device)
    terms = []
    cross = np.flatnonzero((parent >= 0)
                           & (labels_np[parent.clip(0)] != labels_np))
    if len(cross):
        i = torch.as_tensor(cross, device=device)
        p = torch.as_tensor(parent[cross], device=device)
        terms.append(F.relu(MINING_REPEL * eff[i]
                            - pair_distance(z_unit, i, p)).square().mean())
    primary = primary_roots(
        dict(is_seed=forest['is_seed'], root=forest['root']),
        labels_np, energy_np, same_truth_seed=True)
    attract = [(int(r), int(p)) for s, p in primary.items() if p is not None
               for r in np.flatnonzero(forest['is_seed'] & (labels_np == s))
               if int(r) != p]
    if attract:
        i = torch.as_tensor([a for a, _ in attract], device=device)
        p = torch.as_tensor([b for _, b in attract], device=device)
        terms.append(F.relu(pair_distance(z_unit, i, p)
                            - MINING_ATTRACT * LOSS_CLUE['dm'])
                     .square().mean())
    if not terms:
        return z_unit.sum() * 0.
    return sum(terms)


def event_clue_terms(z_unit, labels, energy, names, *, backend='torch',
                     chunk=1024):
    """CLUE-aware term values for one event; unknown LCs already dropped."""
    wanted = set(names)
    out = {}
    if 'contamination' in wanted:
        out['contamination'] = contamination_term(z_unit, labels, energy,
                                                  chunk=chunk)
    forest = None
    if wanted & {'follower', 'seed', 'mining'}:
        forest = hard_forest(z_unit, energy, backend=backend)
    if wanted & {'follower', 'seed'}:
        out.update(follower_seed_pass(z_unit, labels, energy, forest,
                                      wanted, chunk=chunk))
    if 'mining' in wanted:
        out['mining'] = mining_term(z_unit, labels, energy, forest)
    return out
