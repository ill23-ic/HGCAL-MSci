"""Truth-guided mechanism diagnostics for a frozen native CLUE partition.

Pure NumPy/SciPy; no torch imports. Categories assign each labelled LC to
exactly one mechanism, so LC counts and energies sum without double counting.
Repairs are counterfactual truth-guided interventions on the parent forest —
diagnostic attributions, not achievable ceilings (the repaired parents use
truth information the algorithm cannot see).
"""
import numpy as np

from clue_reference import distance_chunks, labels_from_forest, reference_clue, terminals
from latent_diagnostics import fragmentation
from metrics import event_metrics

CROSS_CATEGORY = {'outranked': 'cross_outranked',
                  'missing_same_truth_parent': 'cross_missing',
                  'unknown_parent': 'cross_unknown'}
REPAIRS = ('R_parent', 'R_root', 'R_rejected', 'R_all')
REPAIR_DOC = ('counterfactual truth-guided diagnostics on the frozen forest; '
              'not achievable ceilings')
DELTA_KEYS = ('ari', 'matching_efficiency', 'matching_purity', 'reco_truth_ratio')


def _effective_distance(rho, rhoc, do, dm):
    return np.where(rho >= rhoc, np.float32(dm), np.float32(do)).astype(np.float32)


def candidate_links(pts, rho, eff, chunk):
    """Per-node native candidate set E_i (indices and float32 distances)."""
    n = len(pts)
    index = np.arange(n)
    cand_idx, cand_dist = [], []
    for start, dist in distance_chunks(pts, chunk):
        here = index[start:start + dist.shape[0]]
        same = rho[None, :] == rho[here, None]
        cand = (rho[None, :] > rho[here, None]) | (
            same & (rho[None, :] > 0) & (index[None, :] > here[:, None]))
        cand &= dist <= eff[here, None]
        for row in range(dist.shape[0]):
            members = np.flatnonzero(cand[row])
            cand_idx.append(members)
            cand_dist.append(dist[row][members])
    return cand_idx, cand_dist


def _native_pick(dist, rho, members):
    """Native tie rule: minimum distance, then larger rho, then larger index."""
    order = np.lexsort((-members, -rho[members], dist))
    return members[order[0]]


def link_subtypes(res, truth, cand_idx):
    """Per-node cross-truth flag and subtype (None unless the link is cross)."""
    parent = res['parent']
    known = truth >= 0
    cross = np.zeros(len(parent), bool)
    subtype = np.empty(len(parent), dtype=object)
    for i in np.flatnonzero(parent >= 0):
        if not known[i] or truth[parent[i]] == truth[i]:
            continue
        cross[i] = True
        if truth[parent[i]] < 0:
            subtype[i] = 'unknown_parent'
        elif (truth[cand_idx[i]] == truth[i]).any():
            subtype[i] = 'outranked'
        else:
            subtype[i] = 'missing_same_truth_parent'
    return cross, subtype


def primary_roots(res, truth, energy, *, same_truth_seed=False):
    """Seed whose basin holds the most s-truth energy (tie: lower index)."""
    primary = {}
    for s in np.unique(truth[truth >= 0]):
        mask = (truth == s) & res['is_seed'][res['root']]
        basin = {}
        roots = np.unique(res['root'][mask])
        for r in roots:
            if res['is_seed'][r] and (not same_truth_seed or truth[r] == s):
                basin[int(r)] = float(energy[(truth == s) & (res['root'] == r)].sum())
        positive = [r for r, e in basin.items() if e > 0]
        primary[int(s)] = min(positive, key=lambda r: (-basin[r], r)) if positive else None
    return primary


def _root_repair_links(is_seed, truth, primary):
    """Collapse each cycle of proposed seed links at its lowest-index seed."""
    links = {}
    for seed in map(int, np.flatnonzero(is_seed)):
        target = primary.get(int(truth[seed]))
        if target is not None and target != seed:
            links[seed] = target

    visited = set()
    collapsed = 0
    for seed in list(links):
        path = {}
        node = seed
        while node in links and node not in visited and node not in path:
            path[node] = len(path)
            node = links[node]
        if node in path:
            cycle_start = path[node]
            retained = min(seed for seed, position in path.items() if position >= cycle_start)
            del links[retained]
            collapsed += 1
        visited.update(path)
    return links, collapsed


def analyse_event(points, weights, truth, energy, dc, rhoc, do, dm, *,
                  result=None, truth_cut=0.7, reco_cut=0.5,
                  fragment_cut=0.05, chunk=512, categories_only=False):
    """Attribute LC mechanisms, optionally returning just the original LC rows."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.int64)
    energy = np.asarray(energy, dtype=np.float64)
    res = result or reference_clue(pts, w, dc, rhoc, do, dm)
    n = len(pts)
    parent, rho = res['parent'], res['rho']
    is_seed, rejected, root = res['is_seed'], res['is_rejected_root'], res['root']
    index = np.arange(n)
    if result is not None:
        if np.any(parent == index):
            raise AssertionError('Parent forest contains a cycle')
        if not np.array_equal(terminals(parent), root):
            raise AssertionError('Supplied forest roots do not match parents')
    known = truth >= 0
    eff = _effective_distance(rho, rhoc, do, dm)
    cand_idx, cand_dist = candidate_links(pts, rho, eff, chunk)
    cross, subtype = link_subtypes(res, truth, cand_idx)
    primary = primary_roots(res, truth, energy)
    category = np.array(['unknown_truth'] * n, dtype=object)
    first_error = np.full(n, -1)
    for i in np.lexsort((index, rho))[::-1]:
        if not known[i]:
            continue
        p = parent[i]
        if p < 0:
            if is_seed[i]:
                category[i] = 'correct' if primary.get(int(truth[i])) == i \
                    else 'extra_seed_fragment'
            else:
                category[i] = 'rejected_branch'
        elif cross[i]:
            category[i] = CROSS_CATEGORY[subtype[i]]
            first_error[i] = i
        else:
            category[i] = category[p]
            first_error[i] = first_error[p]
    final_root_truth_matches = truth[root] == truth

    lcs = [dict(lc=int(i), truth=int(truth[i]), energy=float(energy[i]),
                category=str(category[i]), label=int(res['labels'][i]),
                parent=int(parent[i]), terminal=int(root[i]),
                is_seed=bool(is_seed[i]), is_rejected_root=bool(rejected[i]),
                first_error_node=int(first_error[i]),
                final_root_truth_matches=bool(final_root_truth_matches[i]))
           for i in range(n)]

    if categories_only:
        return dict(lcs=lcs)

    root_repair_links, root_cycles_collapsed = _root_repair_links(is_seed, truth, primary)
    seeds_own = {int(s): int((is_seed & (truth == s)).sum())
                 for s in np.unique(truth[known])}

    order_asc = np.lexsort((index, rho))
    subtree_lcs = np.ones(n, dtype=np.int64)
    subtree_energy = energy.copy()
    for i in order_asc:
        if parent[i] >= 0:
            subtree_lcs[parent[i]] += subtree_lcs[i]
            subtree_energy[parent[i]] += subtree_energy[i]

    links = []
    for i in np.flatnonzero(cross):
        links.append(dict(kind='cross_link', node=int(i), parent=int(parent[i]),
                          subtype=str(subtype[i]), node_truth=int(truth[i]),
                          parent_truth=int(truth[parent[i]]),
                          subtree_lcs=int(subtree_lcs[i]),
                          subtree_energy=float(subtree_energy[i]),
                          counts_overlap=True))
    for s, p in primary.items():
        for r in np.flatnonzero(is_seed & (truth == s)):
            if p is None or int(r) != p:
                links.append(dict(kind='extra_seed', node=int(r), parent=-1,
                                  subtype='nonprimary_seed', node_truth=int(s),
                                  parent_truth=int(truth[p]) if p is not None else -1,
                                  subtree_lcs=int(subtree_lcs[r]),
                                  subtree_energy=float(subtree_energy[r]),
                                  counts_overlap=True))
    for r in np.flatnonzero(rejected & known):
        links.append(dict(kind='rejected_root', node=int(r), parent=-1,
                          subtype='rejected_root', node_truth=int(truth[r]),
                          parent_truth=-1, subtree_lcs=int(subtree_lcs[r]),
                          subtree_energy=float(subtree_energy[r]),
                          counts_overlap=True))

    particles, reco_clusters = fragmentation(truth, res['labels'], energy, fragment_cut)
    frag_by_truth = {r['truth_id']: r for r in particles}
    showers = []
    for s in np.unique(truth[known]):
        s = int(s)
        p = primary.get(s)
        frag = frag_by_truth.get(s, {})
        showers.append(dict(truth_id=s, n_lcs=int((truth == s).sum()),
                            energy=float(energy[truth == s].sum()),
                            primary_root=-1 if p is None else int(p),
                            no_seed=p is None,
                            primary_root_truth=-1 if p is None else int(truth[p]),
                            own_truth_seeds=seeds_own[s],
                            extra_seed_roots=max(0, seeds_own[s] - 1),
                            assigned_fraction=frag.get('assigned_fraction'),
                            n_reco_significant=frag.get('n_reco_significant'),
                            effective_fragments=frag.get('effective_fragments'),
                            largest_fragment_fraction=frag.get('largest_fragment_fraction')))

    metrics = event_metrics(res['labels'], truth, energy, truth_cut, reco_cut)
    event = dict(n_lcs=n, labelled_lcs_truth=int(known.sum()),
                 followers=int((parent >= 0).sum()),
                 cross_links=int(cross.sum()),
                 cross_outranked=int((subtype == 'outranked').sum()),
                 cross_missing=int((subtype == 'missing_same_truth_parent').sum()),
                 cross_unknown=int((subtype == 'unknown_parent').sum()),
                 seeds=int(is_seed.sum()), rejected_roots=int(rejected.sum()),
                 root_repair_cycles_collapsed=root_cycles_collapsed,
                 extra_seed_roots=int(sum(max(0, v - 1) for v in seeds_own.values())),
                 showers_no_seed=int(sum(1 for v in primary.values() if v is None)))

    base_parent = parent.copy()
    repairs = {}
    for kind in REPAIRS:
        new_parent = base_parent.copy()
        if kind in ('R_parent', 'R_all'):
            for i in np.flatnonzero(cross & (subtype == 'outranked')):
                same = truth[cand_idx[i]] == truth[i]
                members, dist = cand_idx[i][same], cand_dist[i][same]
                new_parent[i] = _native_pick(dist, rho, members)
        if kind in ('R_root', 'R_all'):
            for seed, target in root_repair_links.items():
                new_parent[seed] = target
        if kind in ('R_rejected', 'R_all'):
            for r in np.flatnonzero(rejected & known):
                p = primary.get(int(truth[r]))
                if p is not None:
                    new_parent[r] = p
        labels = labels_from_forest(new_parent, is_seed)
        repaired = event_metrics(labels, truth, energy, truth_cut, reco_cut)
        deltas = {key: (None if repaired[key] is None or metrics[key] is None
                        else repaired[key] - metrics[key]) for key in DELTA_KEYS}
        repairs[kind] = dict(labels=labels, metrics=repaired, deltas=deltas,
                             note=REPAIR_DOC)

    return dict(event=event, metrics=metrics, lcs=lcs, links=links,
                showers=showers, reco=reco_clusters, repairs=repairs,
                result=res, candidates=(cand_idx, cand_dist))
