"""Tests for the soft CLUE membership surrogate (P3 step 1, synthetic CPU)."""
import unittest

import numpy as np
import torch

import clue_soft_membership as sm
from clue_losses import hard_forest
from clue_reference import partitions_equal, reference_clue


def unit(x, dtype=np.float32):
    """L2-normalised rows as a torch tensor of the given dtype."""
    t = torch.as_tensor(np.asarray(x, dtype=dtype))
    return torch.nn.functional.normalize(t, dim=-1)


def fuzz_event(rng, n=None):
    """Synthetic 3D unit-sphere event: tight blobs + isolated points.

    Returns (z float64 (n,3), energy float64 (n,), truth int64 (n,)).
    Truth is the generator's shower id; isolated points are singletons.
    Blobs stay tight (spread <= .015) so intra-blob pairs fall inside dc,
    centres sit >= .9 apart (outside every candidate window), and energy
    ranges keep rho polarised away from rhoc.
    """
    n = int(n if n is not None else rng.integers(50, 501))
    k = int(rng.integers(2, 6))
    for _ in range(30):
        centres = rng.normal(size=(k, 3))
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        d2 = 2. - 2. * centres @ centres.T
        np.fill_diagonal(d2, np.inf)
        if np.sqrt(d2).min() > .9:
            break
    pts, truth, w = [], [], []
    remaining = n
    for ci, centre in enumerate(centres):
        size = min(remaining - (k - ci), int(rng.integers(5, 20)))
        size = max(size, 1)
        spread = float(rng.uniform(.008, .015))
        blob = centre + spread * rng.normal(size=(size, 3))
        blob /= np.linalg.norm(blob, axis=1, keepdims=True)
        weights = rng.uniform(.015, .04, size)
        weights[rng.integers(size)] = rng.uniform(1., 2.)  # dense core LC
        pts.append(blob)
        truth.append(np.full(size, ci))
        w.append(weights)
        remaining -= size
    if remaining:
        iso = rng.normal(size=(remaining, 3))
        iso /= np.linalg.norm(iso, axis=1, keepdims=True)
        pts.append(iso)
        truth.append(np.arange(k, k + remaining))
        w.append(rng.uniform(.02, .10, remaining))
    z = np.concatenate(pts)
    return (z, np.concatenate(w), np.concatenate(truth))


def _hard_side(z, w):
    """Reference result and torch forest (hard side of one event)."""
    ref = reference_clue(z.astype(np.float32), np.asarray(w), sm.DC,
                         sm.RHOC, sm.DO, sm.DM)
    zt = torch.as_tensor(z, dtype=torch.float64)
    wt = torch.as_tensor(w, dtype=torch.float64)
    forest = hard_forest(zt, wt, backend='torch', chunk=1024)
    return ref, forest, zt, wt


def _rejection_reason(z, w, ref, forest, out, tau):
    """Return the first filter reason, or None when the event is clean.

    The plan's boundary bands only: no rho within 1e-4 of rhoc, no pair
    distance within 1e-4 of dc or of the node's hard eff (outranking
    candidates within the candidate window), no exact density or
    candidate-distance ties, and no torch-forest vs reference
    discrepancy. Near-equal candidate distances (gap < ~50 * tau) leave
    the tau-softmax undecided; instead of a distance heuristic we detect
    the undecided case directly as absorption mass split across two
    distinct roots (runner-up share > 5%).
    """
    rho = ref['rho']
    if (np.abs(rho - sm.RHOC) < 1e-4).any():
        return 'rho_near_rhoc'
    if np.unique(rho).size != rho.size:
        return 'rho_tie'
    if not (np.array_equal(forest['parent'], ref['parent'])
            and np.array_equal(forest['is_seed'], ref['is_seed'])
            and np.array_equal(forest['labels'], ref['labels'])):
        return 'forest_mismatch'
    n = len(z)
    index = np.arange(n)
    higher = (rho[None, :] > rho[:, None]) | (
        (rho[None, :] == rho[:, None]) & (rho[None, :] > 0)
        & (index[None, :] > index[:, None]))
    eff_hard = np.where(rho >= sm.RHOC, np.float32(sm.DM),
                        np.float32(sm.DO))
    d = np.sqrt(np.clip(2. - 2. * z @ z.T, 0., None))
    if (np.abs(d - sm.DC) < 1e-4).any():
        return 'd_near_dc'
    for i in range(n):
        cand = np.flatnonzero(
            higher[i] & (d[i] <= sm.CANDIDATE_FACTOR * eff_hard[i]))
        if (np.abs(d[i, cand] - eff_hard[i]) < 1e-4).any():
            return 'd_near_eff'
        if np.unique(d[i, cand]).size != cand.size:
            return 'd_tie'
    # Undecided tau-softmax: absorption mass split over distinct roots.
    R = out['R'].detach().cpu().numpy()
    total = R.sum(1)
    for i in np.flatnonzero(total > .01):
        share = np.sort(R[i] / total[i])
        if len(share) > 1 and share[-2] > .05:
            return 'split_absorption'
    return None


def _event_is_clean(z, w, ref, forest, out, tau=1e-5):
    return _rejection_reason(z, w, ref, forest, out, tau) is None


class HardLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_agreement_50_fuzz_events(self):
        from collections import Counter
        rng = np.random.default_rng(7)
        got, attempts = 0, 0
        reasons = Counter()
        while got < 50 and attempts < 2000:
            z, w, _ = fuzz_event(rng)
            attempts += 1
            ref, forest, zt, wt = _hard_side(z, w)
            out = sm.soft_membership(zt, wt, tau=1e-5, temperature=1e-5,
                                     forest=forest)
            reason = _rejection_reason(z, w, ref, forest, out, 1e-5)
            if reason is not None:
                reasons[reason] += 1
                continue
            labels = sm.hard_labels_from_membership(out)
            check = partitions_equal(labels, ref['labels'])
            self.assertTrue(check['equal'],
                            (attempts, got, check))
            got += 1
        print(f'\nclean {got}/50 in {attempts} draws; rejections '
              f'{dict(reasons)}')
        self.assertEqual(got, 50, f'only {got}/50 clean events')

    def test_gate_width_matches_point1_rhoc_at_training_temperature(self):
        # At T = dc/10 the temperature-scaled gate width rhoc*T/dc equals
        # the earlier fixed .1*rhoc exactly - and the returned g matches
        # sigmoid((rho~ - rhoc) / (.1*rhoc)) computed from rho~ directly.
        self.assertAlmostEqual(
            sm.RHOC * (sm.DC / 10.) / sm.DC, .1 * sm.RHOC)
        rng = np.random.default_rng(6)
        z, w, _ = fuzz_event(rng, n=80)
        zt = torch.as_tensor(z, dtype=torch.float64)
        wt = torch.as_tensor(w, dtype=torch.float64)
        out = sm.soft_membership(zt, wt, tau=1e-5,
                                 temperature=sm.DC / 10.)
        d = torch.sqrt(torch.clamp(2. - 2. * zt @ zt.T, min=0.) + 1e-12)
        d.fill_diagonal_(float('inf'))
        rho_soft = wt + .5 * (torch.sigmoid(
            (sm.DC - d) / (sm.DC / 10.)) * wt[None, :]).sum(1)
        expected = torch.sigmoid((rho_soft - sm.RHOC) / (.1 * sm.RHOC))
        torch.testing.assert_close(out['g'], expected, rtol=1e-9,
                                   atol=1e-9)

    def test_hand_cases(self):
        cases = self._hand_cases()
        for name, z, w in cases:
            ref, forest, zt, wt = _hard_side(np.asarray(z),
                                             np.asarray(w))
            out = sm.soft_membership(zt, wt, tau=1e-5, temperature=1e-5,
                                     forest=forest)
            labels = sm.hard_labels_from_membership(out)
            check = partitions_equal(labels, ref['labels'])
            self.assertTrue(check['equal'], (name, labels,
                                             ref['labels'], check))

    @staticmethod
    def _hand_cases():
        cases = []
        # Rejected root with followers: low-energy apex outranked by no
        # one, followers inside do - everything must be -1.
        a = np.array([1., 0., 0.])
        b = np.array([np.cos(.35), np.sin(.35), 0.])
        c = np.array([np.cos(.45), -np.sin(.45), 0.])
        z = np.stack([a, b, c])
        cases.append(('rejected_root', z, [.4, .05, .06]))
        # rhoc boundary: isolated points just below and just above.
        d = np.array([1., 0., 0.])
        e = np.array([0., 1., 0.])
        cases.append(('rhoc_boundary', np.stack([d, e]), [.49, .55]))
        # Equal-density tie: identical weights within do, outside dc of
        # everything else - the index rule must pick the higher index.
        f = np.array([1., 0., 0.])
        g = np.array([np.cos(.3), np.sin(.3), 0.])
        cases.append(('density_tie', np.stack([f, g]), [.6, .6]))
        # Duplicate points at the same position.
        h = np.array([1., 0., 0.])
        cases.append(('duplicates', np.stack([h, h, np.array([0., 0., 1.])]),
                      [.6, .6, .05]))
        return cases


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_triangular_rowsums_leak(self):
        rng = np.random.default_rng(3)
        checked = 0
        while checked < 5:
            z, w, _ = fuzz_event(rng)
            ref, forest, zt, wt = _hard_side(z, w)
            out = sm.soft_membership(zt, wt, tau=1e-5, temperature=1e-5,
                                     forest=forest)
            if not _event_is_clean(z, w, ref, forest, out):
                continue
            P = out['P'].detach().cpu().numpy()
            self.assertEqual(float(np.abs(np.triu(P)).max()), 0.)
            R = out['R'].detach().cpu().numpy()
            leak = out['leak'].detach().cpu().numpy()
            np.testing.assert_allclose(
                R.sum(1), 1. - leak, rtol=0., atol=1e-9)
            self.assertLess(float(np.abs(leak).max()), 1e-3)
            checked += 1

    def test_chunked_equals_unchunked(self):
        rng = np.random.default_rng(4)
        z, w, _ = fuzz_event(rng, n=200)
        zt = torch.as_tensor(z, dtype=torch.float64)
        wt = torch.as_tensor(w, dtype=torch.float64)
        forest = hard_forest(zt, wt, backend='torch', chunk=1024)
        a = sm.soft_membership(zt, wt, tau=.02, temperature=.008,
                               forest=forest, chunk=64)
        b = sm.soft_membership(zt, wt, tau=.02, temperature=.008,
                               forest=forest, chunk=4096)
        torch.testing.assert_close(a['m'], b['m'], rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(a['P'], b['P'], rtol=1e-9, atol=1e-9)


class GradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_finite_gradients_both_losses(self):
        rng = np.random.default_rng(5)
        z_np, w_np, truth = fuzz_event(rng, n=120)
        z = torch.as_tensor(z_np, dtype=torch.float32).requires_grad_(
            True)
        energy = torch.as_tensor(w_np, dtype=torch.float32)
        out = sm.soft_membership(z, energy, tau=.02,
                                 temperature=sm.DC / 10.)
        labels = torch.as_tensor(truth)
        bce = sm.comembership_bce(out['m'], labels, (0,), 0)
        elo = sm.energy_overlap_loss(out['m'], labels, energy)
        self.assertTrue(torch.isfinite(bce) and torch.isfinite(elo))
        (bce + elo).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        # The detached order / roots / forest side carry no gradient.
        self.assertIsInstance(out['P_order'], np.ndarray)
        self.assertIsInstance(out['roots'], np.ndarray)


class LossTests(unittest.TestCase):
    def test_energy_overlap_perfect_zero(self):
        m = torch.as_tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        labels = torch.as_tensor([0, 0, 1, 1])
        energy = torch.as_tensor([.5, .5, .3, .3])
        loss = sm.energy_overlap_loss(m, labels, energy)
        self.assertAlmostEqual(float(loss), 0., places=6)

    def test_energy_overlap_merged_split_positive(self):
        labels = torch.as_tensor([0, 0, 1, 1])
        energy = torch.ones(4)
        merged = torch.as_tensor([[1.], [1.], [1.], [1.]])
        self.assertGreater(
            float(sm.energy_overlap_loss(merged, labels, energy)), 0.)
        split = torch.as_tensor([[1., 0.], [0., 1.], [0., 1.], [0., 1.]])
        self.assertGreater(
            float(sm.energy_overlap_loss(split, labels, energy)), 0.)
        noisy = torch.as_tensor([[1., 0.], [1., 0.], [0., 1.], [.5, .5]])
        self.assertGreater(
            float(sm.energy_overlap_loss(noisy, labels, energy)), 0.)

    def test_bce_deterministic_and_balanced(self):
        rng = np.random.default_rng(9)
        m = torch.as_tensor(rng.uniform(0., 1., (30, 3)))
        labels = torch.as_tensor([0] * 10 + [1] * 10 + [2] * 10)
        a = sm.comembership_bce(m, labels, (3,), 0, max_pairs=5)
        b = sm.comembership_bce(m, labels, (3,), 0, max_pairs=5)
        self.assertEqual(float(a), float(b))
        ii, jj, same = sm._sample_pairs(labels.numpy(), (3,), 0, 5)
        self.assertEqual(int(same.sum()), 5)
        self.assertEqual(int((~same).sum()), 5)
        ii2, jj2, same2 = sm._sample_pairs(labels.numpy(), (3,), 1, 5)
        self.assertFalse(np.array_equal(same, same2)
                         and np.array_equal(ii, ii2)
                         and np.array_equal(jj, jj2),
                         'epoch must change the draw')


if __name__ == '__main__':
    unittest.main()
