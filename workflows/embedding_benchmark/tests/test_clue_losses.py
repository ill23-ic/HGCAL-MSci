"""Tests for the CLUE-aware P2 loss terms (synthetic, CPU)."""
import unittest

import numpy as np
import torch

import clue_losses as cl


def unit(x):
    """L2-normalised rows as a float32 tensor requiring grad."""
    t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return torch.nn.functional.normalize(t, dim=-1)


def random_event(seed=0, n=40, dim=3, classes=(0, 1)):
    rng = np.random.default_rng(seed)
    z = unit(rng.normal(size=(n, dim)))
    labels = torch.as_tensor(rng.choice(classes, n))
    energy = torch.as_tensor(rng.uniform(.5, 3., n), dtype=torch.float32)
    return z, labels, energy


class TermTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mining_does_not_pull_a_seed_towards_another_truth_shower(self):
        labels = torch.tensor([1, 0, 0])
        energy = torch.tensor([4., 2., .75])
        for backend in ('reference', 'torch'):
            with self.subTest(backend=backend):
                angles = torch.tensor([0., .05, .8], requires_grad=True)
                points = torch.stack((angles.cos(), angles.sin(), angles * 0), dim=1)
                forest = cl.hard_forest(points, energy, backend=backend)
                self.assertEqual(forest['parent'].tolist(), [-1, 0, -1])
                loss = cl.mining_term(points, labels, energy, forest)
                grad, = torch.autograd.grad(loss, angles)
                self.assertLess(float(grad[1]), 0.)
                self.assertEqual(float(grad[2]), 0.)

    def test_finite_losses_and_grads(self):
        names = ('contamination', 'follower', 'seed', 'mining')
        for backend in ('reference', 'torch'):
            z, labels, energy = random_event(1)
            z = z.clone().requires_grad_(True)
            out = cl.event_clue_terms(z, labels, energy, names,
                                      backend=backend)
            self.assertEqual(set(out), set(names))
            total = sum(out.values())
            self.assertTrue(torch.isfinite(total), (backend, out))
            total.backward()
            self.assertTrue(torch.isfinite(z.grad).all())

    def test_degenerate_events(self):
        names = ('contamination', 'follower', 'seed', 'mining')
        cases = [
            # Duplicated points (identical rho ties).
            dict(z=[[1., 0., 0.]] * 6, labels=[0, 0, 0, 1, 1, 1]),
            # A single LC and a single shower.
            dict(z=[[0., 0., 1.]], labels=[0]),
            dict(z=[[1., 0., 0.], [.99, .1, 0.], [0., 1., 0.]], labels=[0] * 3),
        ]
        for case in cases:
            z = unit(case['z']).requires_grad_(True)
            labels = torch.as_tensor(case['labels'])
            energy = torch.ones(len(case['z']))
            out = cl.event_clue_terms(z, labels, energy, names)
            for name, value in out.items():
                self.assertTrue(torch.isfinite(value), (name, case))
            sum(out.values()).backward()
            self.assertTrue(torch.isfinite(z.grad).all())

    def test_all_unknown_gives_zero_with_grad(self):
        # The caller drops unknown LCs; an empty event must yield a
        # differentiable zero so batch stacking stays in the graph.
        z = torch.zeros(0, 3, requires_grad=True)
        labels = torch.zeros(0, dtype=torch.long)
        energy = torch.zeros(0)
        out = cl.event_clue_terms(z, labels, energy,
                                  ('contamination', 'follower', 'seed',
                                   'mining'))
        for value in out.values():
            self.assertEqual(float(value), 0.)
            value.backward()

    def test_ideal_configuration_is_zero(self):
        # Two well-separated single-peak blobs, tight within dc: one true
        # seed per shower, no cross-truth structure at all.
        rng = np.random.default_rng(2)
        blobs = []
        for centre in ([1., 0., 0.], [0., 1., 0.]):
            blobs.append(np.asarray(centre)[None, :]
                         + rng.normal(scale=.005, size=(8, 3)))
        points = np.concatenate(blobs)
        z = unit(points)
        labels = torch.as_tensor([0] * 8 + [1] * 8)
        energy = torch.ones(16)
        out = cl.event_clue_terms(z, labels, energy,
                                  ('contamination', 'follower', 'seed',
                                   'mining'))
        self.assertLess(float(out['contamination']), 1e-3)
        self.assertLess(float(out['follower']), 1e-3)
        self.assertLess(float(out['seed']), 1e-3)
        self.assertEqual(float(out['mining']), 0.)
        forest = cl.hard_forest(z, energy)
        self.assertEqual(int(forest['is_seed'].sum()), 2)


def cross_truth_link_event():
    """Dense cluster A (truth 0) plus truth-1 pair B2/B1; B2 parents into A.

    B2 sits just inside do of A so its detached parent is an A LC
    (cross-truth). B1 is a same-truth higher-rho candidate a bit further
    out, so the follower term can pull B2 back toward its own shower.
    """
    rng = np.random.default_rng(3)
    a = np.asarray([1., 0., 0.])[None, :] + rng.normal(scale=.01, size=(8, 3))
    b2 = np.asarray([[np.cos(.5), np.sin(.5), 0.]])   # d(A) ~= .49 < do
    b1 = np.asarray([[np.cos(1.05), np.sin(1.05), 0.]])  # d(B2) ~= .54
    z = unit(np.concatenate([a, b2, b1]))
    labels = torch.as_tensor([0] * 8 + [1, 1])
    # w(B2) = .3 -> rho .3 < rhoc -> B2 follows; w(B1) = 1.5 -> rho 1.5 seeds.
    energy = torch.cat([torch.ones(8), torch.tensor([.3, 1.5])])
    return z, labels, energy


def cross_truth_parent_count(z, labels, energy):
    forest = cl.hard_forest(z, energy)
    parent = forest['parent']
    lab = labels.numpy()
    return int(((parent >= 0) & (lab[parent.clip(0)] != lab)).sum())


def contaminated_pair_count(z, labels):
    d = torch.cdist(z.double(), z.double()).numpy()
    lab = labels.numpy()
    cross = (d <= cl.LOSS_CLUE['dc']) & (lab[:, None] != lab[None, :])
    return int(cross.sum())


def soft_seed_violation(z, labels, energy):
    value = cl.event_clue_terms(z, labels, energy, ('seed',))['seed']
    return float(value)


class ViolationReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def sgd(self, z0, labels, energy, term, steps=60, lr=.05):
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.SGD([z], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            out = cl.event_clue_terms(z, labels, energy, (term,))
            out[term].backward()
            opt.step()
            with torch.no_grad():
                z.copy_(torch.nn.functional.normalize(z.detach(), dim=-1))
        return z.detach()

    def test_cross_truth_links_reduce(self):
        for term in ('follower', 'mining'):
            z0, labels, energy = cross_truth_link_event()
            before = cross_truth_parent_count(z0, labels, energy)
            self.assertEqual(before, 1)
            z1 = self.sgd(z0, labels, energy, term)
            self.assertLess(cross_truth_parent_count(z1, labels, energy),
                            before)

    def test_contamination_mass_reduces(self):
        # Same-truth cluster plus a stray LC of the other truth just inside dc.
        rng = np.random.default_rng(4)
        a = np.asarray([1., 0., 0.])[None, :] + rng.normal(scale=.01,
                                                         size=(6, 3))
        b = np.asarray([[np.cos(.07), np.sin(.07), 0.],
                        [0., 0., 1.]])
        z0 = unit(np.concatenate([a, b]))
        labels = torch.as_tensor([0] * 6 + [1, 1])
        energy = torch.ones(8)
        before = contaminated_pair_count(z0, labels)
        self.assertGreater(before, 0)
        z1 = self.sgd(z0, labels, energy, 'contamination', lr=.1)
        self.assertLess(contaminated_pair_count(z1, labels), before)

    def test_seed_violation_reduces(self):
        # A lone high-rho LC just outside a same-truth cluster's effective
        # reach: a second hard seed whose soft mass sits on a live gradient.
        rng = np.random.default_rng(5)
        a = np.asarray([1., 0., 0.])[None, :] + rng.normal(scale=.01,
                                                         size=(4, 3))
        b = np.asarray([[np.cos(.27), np.sin(.27), 0.]])
        c = np.asarray([0., 0., 1.])[None, :] + rng.normal(scale=.01,
                                                         size=(6, 3))
        z0 = unit(np.concatenate([a, b, c]))
        labels = torch.as_tensor([0] * 5 + [1] * 6)
        energy = torch.cat([torch.ones(4), torch.tensor([.6]),
                            torch.ones(6)])
        forest = cl.hard_forest(z0, energy)
        shower0_seeds = int((forest['is_seed'][:5]).sum())
        self.assertEqual(shower0_seeds, 2)
        before = soft_seed_violation(z0, labels, energy)
        self.assertGreater(before, .1)
        z1 = self.sgd(z0, labels, energy, 'seed')
        after = soft_seed_violation(z1, labels, energy)
        self.assertLess(after, before)
        forest1 = cl.hard_forest(z1, energy)
        self.assertLessEqual(int((forest1['is_seed'][:5]).sum()),
                             shower0_seeds)


class ForestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_detached_forest_not_in_graph(self):
        z, labels, energy = random_event(6)
        z = z.clone().requires_grad_(True)
        forest = cl.hard_forest(z, energy)
        for key in ('rho', 'delta', 'eff', 'points', 'weights'):
            self.assertIsInstance(forest[key], np.ndarray)
        loss = cl.event_clue_terms(z, labels, energy,
                                   ('follower',))['follower']
        grads = torch.autograd.grad(loss, z)[0]
        self.assertTrue(torch.isfinite(grads).all())
        # The forest inputs carry no grad even though they fed the loss.
        self.assertFalse(
            torch.as_tensor(forest['points']).requires_grad)
        for key in ('rho_t', 'eff_t', 'parent_t', 'is_seed_t'):
            self.assertFalse(forest[key].requires_grad)

    def test_vectorised_masks_match_numpy_oracle(self):
        # Device-resident chunk masks vs the NumPy candidate oracles on fuzz
        # (generic positions, no near-boundary distances to flip).
        for backend in ('reference', 'torch'):
            for trial in range(4):
                z, labels, energy = random_event(
                    40 + trial, n=int(np.random.default_rng(trial)
                                      .integers(20, 70)))
                forest = cl.hard_forest(z, energy, backend=backend)
                cand_t, same_t, jstar_t = cl.materialise_masks(
                    z, forest, labels, chunk=512)
                cand_np, same_np = cl._candidate_masks(
                    cl.candidate_set(forest), labels.numpy())
                jstar_np = cl.fallback_targets(forest, labels.numpy())
                np.testing.assert_array_equal(cand_t.cpu().numpy(), cand_np)
                np.testing.assert_array_equal(same_t.cpu().numpy(), same_np)
                np.testing.assert_array_equal(jstar_t.cpu().numpy(),
                                              jstar_np)

    def test_chunked_equals_unchunked(self):
        z, labels, energy = random_event(7, n=24)
        names = ('contamination', 'follower', 'seed', 'mining')
        for backend in ('reference', 'torch'):
            coarse = cl.event_clue_terms(z, labels, energy, names,
                                         backend=backend, chunk=1024)
            fine = cl.event_clue_terms(z, labels, energy, names,
                                       backend=backend, chunk=3)
            for name in names:
                torch.testing.assert_close(coarse[name], fine[name],
                                           rtol=1e-5, atol=1e-6)

    def test_torch_backend_matches_reference(self):
        rng = np.random.default_rng(8)
        for trial in range(6):
            z, labels, energy = random_event(20 + trial, n=rng.integers(5, 80))
            ref = cl.hard_forest(z, energy, backend='reference')
            alt = cl.hard_forest(z, energy, backend='torch')
            np.testing.assert_allclose(ref['rho'], alt['rho'], atol=1e-9)
            np.testing.assert_array_equal(ref['parent'], alt['parent'])
            np.testing.assert_array_equal(ref['is_seed'], alt['is_seed'])
            np.testing.assert_array_equal(ref['root'], alt['root'])
            np.testing.assert_array_equal(ref['labels'], alt['labels'])


class SchedulerTests(unittest.TestCase):
    def test_warmup_then_cosine(self):
        from train import learning_rate_factor
        planned, warmup = 100, 10
        self.assertAlmostEqual(learning_rate_factor(0, planned, warmup),
                               1 / warmup)
        self.assertAlmostEqual(
            learning_rate_factor(warmup - 1, planned, warmup), 1.)
        self.assertAlmostEqual(learning_rate_factor(warmup, planned, warmup),
                               1.)
        self.assertAlmostEqual(
            learning_rate_factor(planned - 1, planned, warmup), 0., places=1)
        mid = learning_rate_factor((planned + warmup) // 2, planned, warmup)
        self.assertGreater(mid, 0.)
        self.assertLess(mid, 1.)
        self.assertTrue(all(
            learning_rate_factor(i, planned, warmup) >= 0
            for i in range(planned)))
        factors = [learning_rate_factor(i, planned, warmup)
                   for i in range(warmup, planned)]
        self.assertEqual(factors, sorted(factors, reverse=True))


if __name__ == '__main__':
    unittest.main()
