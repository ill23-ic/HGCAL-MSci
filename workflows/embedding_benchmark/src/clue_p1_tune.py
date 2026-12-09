"""P1 CLUE readout optimisation over the archived four-family exports.

Stage A jobs (config index 0..7) tune (space, weight) on transformer_clue
calibration-half events with a scrambled Sobol search over flat-kernel CLUE
parameters. merge-a ranks stage-A configs and writes the stage-B plan
(top-2 (space, weight) x gaus/exp kernels on transformer_clue, then
edgeconv_clue and max_geo_recipe flat searches). Stage-B jobs run one plan
entry each. final scores every selected setting once on the reporting half
with paired bootstrap vs each route's archived frozen setting.

Tuning jobs cluster calibration events only; reporting events are never
clustered outside final mode and test records are never opened.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.stats import qmc

from clue_diagnostics import analyse_event
from clue_p0_pilot import (ARI_ATOL, EXPECTED_MEAN_EVENT_ARI,
                           FROZEN_TRANSFORMER_PARAMETERS, RECO_CUT, TRUTH_CUT,
                           assign_strata, identity_stage, load_event)
from clue_reference import (FLAT, native_labels, partitions_equal,
                            reference_clue, validate_kernel)
from io_utils import sha256, write_csv, write_json
from latent_diagnostics import clean_json
from metrics import event_metrics, normalize

SOBOL_SEED = 20261201
BOOTSTRAP_SEED = 20261203
BOOTSTRAP_DRAWS = 20000
KERNEL_AMP = 0.5
SPACES = ('unit', 'raw')
WEIGHTS = ('one', 'E', 'sqrtE', 'log1pE')
ROUTE_DIRS = dict(transformer_clue='transformer_clue',
                  edgeconv_clue='edgeconv_clue',
                  max_geo_recipe='max_geo_recipe')
FROZEN_MAX = dict(dc=0.3, rhoc=0.5, do=2.1, dm=0.8999999999999999,
                  metric='euclidean')
_ARCHIVED_PARAMETERS = {k: FROZEN_TRANSFORMER_PARAMETERS[k]
                        for k in ('dc', 'rhoc', 'do', 'dm')}
FROZEN_READOUT = {
    'transformer_clue': dict(space='unit', weight='E', kernel=FLAT,
                             params=dict(_ARCHIVED_PARAMETERS)),
    'edgeconv_clue': dict(space='unit', weight='E', kernel=FLAT,
                          params=dict(_ARCHIVED_PARAMETERS)),
    'max_geo_recipe': dict(space='raw', weight='E', kernel=FLAT,
                           params={k: FROZEN_MAX[k] for k in ('dc', 'rhoc', 'do', 'dm')}),
}
ARCHIVED_GRID = [dict(dc=d, rhoc=r, do=7 * d, dm=3 * d)
                 for d in (.03, .05, .08, .12, .2, .3, .5, .8) for r in (.5, 2.)]
ARCHIVED_GRID.append(dict(dc=.15, rhoc=1., do=1., dm=.45))
# Archived comparison.csv mean event ARI per route for the final replay gate.
ARCHIVED_MEAN_EVENT_ARI = dict(transformer_clue=EXPECTED_MEAN_EVENT_ARI,
                               edgeconv_clue=0.3589334324190807,
                               max_geo_recipe=0.3463195012926758)
# Constants assert the archived EXPORT.json parameters per route; the values
# used are always the EXPORT ones outside --skip-export-hashes smoke mode.
EXPECTED_PARAMETERS = dict(transformer_clue=FROZEN_TRANSFORMER_PARAMETERS,
                           edgeconv_clue=FROZEN_TRANSFORMER_PARAMETERS,
                           max_geo_recipe=FROZEN_MAX)


def max_identity_stage(run_dir, n_events, skip_export, sibling_dir):
    """P0-style identity checks for the max-recipe export (route max_geo_recipe)."""
    run_dir = Path(run_dir)
    checks = []
    export = None

    def check(name, ok, detail=''):
        checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))

    run_json_path = run_dir / 'RUN.json'
    if not skip_export:
        check('RUN.json exists', run_json_path.is_file())
        if run_json_path.is_file():
            run_json = json.loads(run_json_path.read_text())
            artifacts = run_json.get('artifacts', {})
            checks.append(dict(check='RUN.json sha256 (recorded)', ok=True,
                               detail=sha256(run_json_path)))
            frozen = run_dir / 'FROZEN_CLUE.json'
            check('FROZEN_CLUE.json sha256', frozen.is_file()
                  and sha256(frozen) == artifacts.get('FROZEN_CLUE.json'))
            manifest = run_dir / 'manifest.json.gz'
            check('manifest.json.gz sha256', manifest.is_file()
                  and sha256(manifest) == run_json.get('reference_manifest_sha256'))
            export_path = run_dir / 'max_geo_recipe' / 'EXPORT.json'
            check('max_geo_recipe/EXPORT.json sha256', export_path.is_file()
                  and sha256(export_path) == artifacts.get('max_geo_recipe/EXPORT.json'))
            if export_path.is_file():
                export = json.loads(export_path.read_text())
                check('EXPORT split', export.get('split') == 'val')
                check('EXPORT lc_cap', export.get('lc_cap') == 0)
                check('EXPORT parameters', export.get('parameters') == FROZEN_MAX,
                      json.dumps(export.get('parameters')))
    else:
        checks.append(dict(check='export_hashes', ok=True,
                           detail='skipped for local smoke (--skip-export-hashes)'))

    route_dir = run_dir / 'max_geo_recipe'
    check('route directory exists', route_dir.is_dir())
    identity_failures = []
    for i in range(n_events):
        try:
            event = load_event(route_dir, i)
        except Exception as exc:
            identity_failures.append(f'max_geo_recipe/event_{i:05d}: {exc}')
            continue
        if export is not None:
            entry = export['files'][i]
            same_file = entry['file'] == f'event_{i:05d}.npz'
            check_npz = sha256(route_dir / entry['file']) == entry['sha256']
            checks.append(dict(check=f'npz sha256 event_{i:05d}',
                               ok=bool(same_file and check_npz)))
            checks.append(dict(check=f'npz entry event_{i:05d}',
                               ok=bool(list(event['event_id']) == list(entry['entry']['event_id'])
                                       and list(event['selected_indices'])
                                       == list(entry['entry']['selected_indices']))))
        if not np.array_equal(event['clustering_points'], event['raw']):
            identity_failures.append(
                f'max_geo_recipe/event_{i:05d}: clustering_points != raw')
        if sibling_dir is not None:
            try:
                sibling = load_event(Path(sibling_dir) / 'transformer_clue', i)
            except Exception as exc:
                identity_failures.append(f'transformer_clue/event_{i:05d}: {exc}')
                continue
            for key in ('event_id', 'selected_indices', 'truth', 'energy'):
                if not np.array_equal(event[key], sibling[key]):
                    identity_failures.append(
                        f'event_{i:05d}: {key} differs max_geo_recipe vs transformer_clue')
    check('npz identity', not identity_failures, '; '.join(identity_failures[:10]))
    ok = all(c['ok'] for c in checks)
    parameters = export['parameters'] if export is not None else dict(FROZEN_MAX)
    return dict(status='ok' if ok else 'failed', checks=checks,
                skip_export_hashes=bool(skip_export),
                checkpoint_sha256=(export or {}).get('timing', {}).get('checkpoint_sha256'),
                parameters=parameters, available_routes=['max_geo_recipe'])


def route_identity(route, run_dir, n_events, skip_export, sibling_dir=None):
    if route == 'max_geo_recipe':
        identity = max_identity_stage(run_dir, n_events, skip_export,
                                      sibling_dir)
    else:
        identity = identity_stage(run_dir, route, n_events, skip_export)
    if not skip_export:
        ok = identity.get('parameters') == EXPECTED_PARAMETERS[route]
        identity['checks'].append(dict(
            check='EXPORT frozen parameters', ok=bool(ok),
            detail=json.dumps(identity.get('parameters'))))
        if not ok:
            identity['status'] = 'failed'
    return identity


def frozen_parameters(route, identity, skip_export):
    """Archived EXPORT.json readout params; constants only in smoke mode."""
    if not skip_export and identity.get('parameters') is not None:
        return ({k: identity['parameters'][k]
                 for k in ('dc', 'rhoc', 'do', 'dm')}, 'EXPORT.json')
    return ({k: EXPECTED_PARAMETERS[route][k]
             for k in ('dc', 'rhoc', 'do', 'dm')}, 'constant (smoke)')


def event_points(event, space):
    if space == 'unit':
        return np.ascontiguousarray(normalize(event['raw']), dtype=np.float32)
    if space == 'raw':
        return np.ascontiguousarray(event['raw'], dtype=np.float32)
    raise ValueError(f'Unknown space {space!r}')


def event_weights(event, weight, e0=None):
    energy = np.asarray(event['energy'], dtype=np.float64)
    if weight == 'one':
        return np.ones(len(energy))
    if weight == 'E':
        return energy
    if weight == 'sqrtE':
        return np.sqrt(energy)
    if weight == 'log1pE':
        if e0 is None:
            raise ValueError('log1pE weights require the calibration E0')
        return np.log1p(energy / e0)
    raise ValueError(f'Unknown weight {weight!r}')


def pooled_e0(events, indices):
    """Median LC energy pooled over the given (calibration) events."""
    energy = np.concatenate(
        [np.asarray(events[i]['energy'], dtype=np.float64) for i in indices])
    return float(np.median(energy))


def distance_bounds(events, indices, space):
    """dc bounds from pooled nearest-other-LC distances over the given events."""
    pooled, zeros = [], 0
    for i in indices:
        pts = np.asarray(event_points(events[i], space), dtype=np.float64)
        if len(pts) < 2:
            continue
        nearest = cKDTree(pts).query(pts, k=2)[0][:, 1]
        zeros += int((nearest == 0).sum())
        pooled.append(nearest[nearest > 0])
    pooled = np.concatenate(pooled) if pooled else np.empty(0)
    if not len(pooled):
        raise ValueError('No positive nearest-neighbour distances available')
    dc_lo, dc_hi = np.quantile(pooled, (0.01, 0.5))
    return dict(dc_lo=float(dc_lo), dc_hi=float(dc_hi), distances=int(len(pooled)),
                zero_distances=zeros)


def log_uniform(u, lo, hi):
    return lo * (hi / lo) ** u


def sobol_trials(n_trials, bounds, median_w, kernel_name):
    """Scrambled Sobol parameter table; 4 dims for flat, 5 with a kernel dim."""
    d = 4 if kernel_name == 'flat' else 5
    us = qmc.Sobol(d, scramble=True, seed=SOBOL_SEED).random(n_trials)
    trials = []
    for u in us:
        dc = float(log_uniform(u[0], bounds['dc_lo'], bounds['dc_hi']))
        m = float(log_uniform(u[1], .5, 200.))
        a = float(log_uniform(u[2], 1., 10.))
        b = float(log_uniform(u[3], 1., 20.))
        entry = dict(dc=dc, rhoc=m * median_w, do=b * dc, dm=a * dc,
                     u_dc=float(u[0]), u_m=float(u[1]), u_a=float(u[2]),
                     u_b=float(u[3]), u_kernel=None, m=m, a=a, b=b,
                     kernel_scale=None, kernel=FLAT)
        if kernel_name == 'gaus':
            s = float(log_uniform(u[4], .25, 1.))
            entry.update(u_kernel=float(u[4]), kernel_scale=s,
                         kernel=('gaus', (s * dc, KERNEL_AMP)))
        elif kernel_name == 'exp':
            c = float(log_uniform(u[4], .5, 5.))
            entry.update(u_kernel=float(u[4]), kernel_scale=c,
                         kernel=('exp', (c / dc, KERNEL_AMP)))
        trials.append(entry)
    return trials


_WORKER_EVENTS = {}
_WORKER_METHOD = 'auto'


def reset_worker_events():
    """Clear all worker scopes before registering a fresh event set."""
    _WORKER_EVENTS.clear()


def register_worker_events(scope, points, weights):
    """Populate one worker scope; call BEFORE creating a fork pool."""
    _WORKER_EVENTS[scope] = list(zip(points, weights))


def _cluster_task(task):
    """Worker: native labels for one event at one setting."""
    scope, index, dc, rhoc, do, dm, kernel = task
    points, weights = _WORKER_EVENTS[scope][index]
    labels, how = native_labels(points, weights, dc, rhoc, do, dm,
                                method=_WORKER_METHOD, kernel=kernel)
    return index, labels, how


def evaluate_labels(indices, scope, params, kernel, pool):
    """Native labels for every requested event index; serial when pool is None."""
    tasks = [(scope, i, params['dc'], params['rhoc'], params['do'],
              params['dm'], kernel) for i in indices]
    if pool is None:
        results = [_cluster_task(task) for task in tasks]
    else:
        results = pool.map(_cluster_task, tasks)
    methods = {how for _, _, how in results}
    return [labels for _, labels, _ in sorted(results)], methods


def event_stat(labels, event):
    """Per-event metrics record used by reporting CSVs and the bootstrap."""
    truth = np.asarray(event['truth'], dtype=np.int64)
    energy = np.asarray(event['energy'], dtype=np.float64)
    met = event_metrics(labels, truth, energy, TRUTH_CUT, RECO_CUT)
    mask = labels < 0
    return dict(ari=met['ari'], matched_showers=met['matched_showers'],
                truth_showers=met['truth_showers'], reco_labelled=met['reco_labelled'],
                matching_efficiency=met['matching_efficiency'],
                matching_purity=met['matching_purity'],
                reco_truth_ratio=met['reco_truth_ratio'],
                rejected_lcs=int(mask.sum()),
                rejected_energy=float(energy[mask].sum()),
                total_energy=float(energy.sum()))


def pooled_metrics(stats):
    """Pool per-event stat dicts into one metrics record."""
    aris = [s['ari'] for s in stats if s['ari'] is not None]
    matched = sum(s['matched_showers'] for s in stats)
    truth_showers = sum(s['truth_showers'] for s in stats)
    reco_labelled = sum(s['reco_labelled'] for s in stats)
    rejected_energy = sum(s['rejected_energy'] for s in stats)
    total_energy = sum(s['total_energy'] for s in stats)
    eff = matched / truth_showers if truth_showers else None
    purity = matched / reco_labelled if reco_labelled else None
    f1 = (2 * eff * purity / (eff + purity)
          if eff is not None and purity is not None and eff + purity > 0 else None)
    return dict(mean_event_ari=float(np.mean(aris)) if aris else None,
                ari_events=len(aris), matching_efficiency=eff,
                matching_purity=purity, f1=f1,
                reco_truth_ratio=reco_labelled / truth_showers if truth_showers else None,
                exact_count_rate=(sum(s['reco_labelled'] == s['truth_showers'] for s in stats)
                                  / len(stats) if stats else None),
                rejected_lcs=sum(s['rejected_lcs'] for s in stats),
                rejected_energy_fraction=rejected_energy / total_energy if total_energy else None)


TRIAL_FIELDS = ('trial', 'kind', 'space', 'weight', 'kernel', 'kernel_params',
                'dc', 'rhoc', 'do', 'dm', 'u_dc', 'u_m', 'u_a', 'u_b',
                'u_kernel', 'm', 'a', 'b', 'kernel_scale', 'selection',
                'parameter', 'factor', 'mean_event_ari', 'ari_events',
                'matching_efficiency', 'matching_purity', 'f1',
                'reco_truth_ratio', 'rejected_lcs', 'rejected_energy_fraction',
                'seconds')


def trial_row(trial, kind, space, weight, kernel, params, metrics, seconds,
              extra=None):
    kname, kparams = validate_kernel(kernel)
    row = dict(trial=trial, kind=kind, space=space, weight=weight, kernel=kname,
               kernel_params=json.dumps(list(kparams)), dc=params['dc'],
               rhoc=params['rhoc'], do=params['do'], dm=params['dm'],
               u_dc=None, u_m=None, u_a=None, u_b=None, u_kernel=None,
               m=None, a=None, b=None, kernel_scale=None, selection=None,
               parameter=None, factor=None, seconds=seconds)
    row.update(metrics)
    if extra:
        row.update(extra)
    return row


def is_candidate(row, space, weight, kernel_name):
    """Selection pool: sobol + grid, plus frozen only when it matches the job."""
    if row['kind'] in ('sobol', 'grid'):
        return True
    if row['kind'] != 'frozen':
        return False
    if row['space'] != space or row['weight'] != weight or row['kernel'] != kernel_name:
        return False
    return kernel_name != 'flat' or json.loads(row['kernel_params']) == list(FLAT[1])


def select_best(rows, space, weight, kernel_name):
    """best_ari / best_f1 selections over the candidate pool; ties -> lower trial."""
    candidates = [r for r in rows if is_candidate(r, space, weight, kernel_name)]
    selected = {}
    for name, key in (('best_ari', 'mean_event_ari'), ('best_f1', 'f1')):
        best = None
        for row in candidates:
            if row[key] is None:
                continue
            if best is None or row[key] > best[key]:
                best = row
        selected[name] = best
    return selected, candidates


def pareto_front(candidates):
    """Non-dominated rows on (matching_efficiency, matching_purity), maximised."""
    def key(row):
        return (row['matching_efficiency'] if row['matching_efficiency'] is not None else -1,
                row['matching_purity'] if row['matching_purity'] is not None else -1)
    front = []
    for row in candidates:
        e, p = key(row)
        dominated = any(
            (oe > e or (oe == e and op > p)) and oe >= e and op >= p
            for oe, p_op in [key(other) for other in candidates if other is not row]
            for op in [p_op])
        if not dominated:
            front.append(row)
    return front


def sensitivity_specs(selected, kernel_name):
    """Absolute x0.5..x1.5 (9 points) per native parameter around a selection."""
    names = ['dc', 'rhoc', 'do', 'dm']
    if kernel_name == 'gaus':
        names.append('std')
    elif kernel_name == 'exp':
        names.append('avg')
    base = {k: selected[k] for k in ('dc', 'rhoc', 'do', 'dm')}
    kparams = list(json.loads(selected['kernel_params']))
    specs = []
    for parameter in names:
        for factor in np.linspace(.5, 1.5, 9):
            params = dict(base)
            kernel = (selected['kernel'], tuple(kparams))
            if parameter in ('std', 'avg'):
                kernel = (selected['kernel'], (kparams[0] * factor, kparams[1]))
            else:
                params[parameter] = base[parameter] * factor
            specs.append(dict(parameter=parameter, factor=float(factor),
                              params=params, kernel=kernel))
    return specs


def search_readout(points, weights, stats_inputs, trials, kernel, frozen, grid,
                   pool, *, space, weight):
    """Sobol + frozen + grid trial evaluation and selection on plain lists.

    points, weights and stats_inputs are aligned per-event lists for the job's
    (space, weight); stats_inputs carries the keys event_stat needs (truth,
    energy). trials are sobol_trials entries. frozen = dict(space, weight,
    kernel, params[, points, weights]); when its space/weight differs from the
    job's, its own points/weights are used (required for serial, and for a
    pool the matching scope must already be registered). grid is a list of
    extra param dicts evaluated with FLAT, or empty. kernel is the job kernel
    name for selection candidacy. With a pool, scopes (space, weight) and
    (frozen.space, frozen.weight) must have been populated by
    register_worker_events BEFORE the fork pool was created; serial (pool
    None) registers them here. Returns rows, the frozen row, selected,
    candidates, the methods used and an evaluate(kernel, params) callable
    bound to the job scope that reuses the trial cache.
    """
    job_scope = (space, weight)
    frozen_scope = (frozen['space'], frozen['weight'])
    if pool is None:
        register_worker_events(job_scope, points, weights)
        register_worker_events(frozen_scope, frozen.get('points', points),
                               frozen.get('weights', weights))
    elif job_scope not in _WORKER_EVENTS or frozen_scope not in _WORKER_EVENTS:
        raise ValueError('Worker scopes missing; call register_worker_events '
                         'for every needed scope before creating the pool')

    methods, cache, rows = set(), {}, []

    def evaluate(scope, kernel_spec, params):
        key = (scope, kernel_spec[0], tuple(kernel_spec[1]), params['dc'],
               params['rhoc'], params['do'], params['dm'])
        if key in cache:
            return cache[key], 0.
        t0 = perf_counter()
        labels, used = evaluate_labels(range(len(stats_inputs)), scope,
                                       params, kernel_spec, pool)
        seconds = perf_counter() - t0
        methods.update(used)
        stats = [event_stat(labels[k], stats_inputs[k])
                 for k in range(len(stats_inputs))]
        metrics = pooled_metrics(stats)
        cache[key] = metrics
        return metrics, seconds

    trial_index = 0
    for entry in trials:
        metrics, seconds = evaluate(job_scope, entry['kernel'], entry)
        rows.append(trial_row(trial_index, 'sobol', space, weight,
                              entry['kernel'], entry, metrics, seconds,
                              {k: entry[k] for k in ('u_dc', 'u_m', 'u_a',
                                                     'u_b', 'u_kernel', 'm',
                                                     'a', 'b',
                                                     'kernel_scale')}))
        trial_index += 1
    metrics, seconds = evaluate(frozen_scope, frozen['kernel'],
                                frozen['params'])
    frozen_row = trial_row(trial_index, 'frozen', frozen['space'],
                           frozen['weight'], frozen['kernel'],
                           frozen['params'], metrics, seconds)
    rows.append(frozen_row)
    trial_index += 1
    for g in (grid or ()):
        metrics, seconds = evaluate(job_scope, FLAT, g)
        rows.append(trial_row(trial_index, 'grid', space, weight, FLAT,
                              g, metrics, seconds))
        trial_index += 1
    selected, candidates = select_best(rows, space, weight, kernel)
    return dict(rows=rows, frozen_row=frozen_row, selected=selected,
                candidates=candidates, methods=methods,
                next_trial=trial_index,
                evaluate=lambda kernel_spec, params:
                    evaluate(job_scope, kernel_spec, params))


def stage_b_plan(config_rows, inputs):
    """Top-2 (space, weight) x {gaus, exp} + edgeconv/max flat jobs (0..5)."""
    ranking = sorted(config_rows,
                     key=lambda r: (-(r['ari_mean_event_ari'] if r['ari_mean_event_ari'] is not None else -1),
                                    r['config_index']))
    top = [(r['space'], r['weight']) for r in ranking[:2]]
    best = top[0]
    jobs = []
    for space, weight in top:
        for kernel in ('gaus', 'exp'):
            jobs.append(dict(job_index=len(jobs), route='transformer_clue',
                             run_dir_key='pure', space=space, weight=weight,
                             kernel=kernel, kernel_amp=KERNEL_AMP))
    for route, run_dir_key in (('edgeconv_clue', 'pure'), ('max_geo_recipe', 'max')):
        jobs.append(dict(job_index=len(jobs), route=route,
                         run_dir_key=run_dir_key, space=best[0], weight=best[1],
                         kernel='flat', kernel_amp=KERNEL_AMP))
    return dict(created_from=[str(d) for d in inputs],
                stage_a_best=dict(space=best[0], weight=best[1]),
                stage_a_top2=[dict(space=s, weight=w) for s, w in top],
                jobs=jobs)


def version_block():
    return dict(numpy=np.__version__, scipy=scipy.__version__,
                python=sys.version.split()[0])


def run_tune(args, job, run_dir, sibling_dir):
    started = perf_counter()
    timings = {}
    output = args.output
    if output.exists():
        raise FileExistsError('Choose a NEW output directory')
    output.mkdir(parents=True)
    route = job['route']
    space, weight, kernel_name = job['space'], job['weight'], job['kernel']
    run_dir = Path(run_dir).resolve()

    t0 = perf_counter()
    route_dir = run_dir / ROUTE_DIRS[route]
    n_available = len(sorted(route_dir.glob('event_*.npz'))) if route_dir.is_dir() else 0
    n_events = min(n_available, args.max_events) if args.max_events else n_available
    if n_events < 1:
        raise ValueError('No exported events found under the route directory')
    identity = route_identity(route, run_dir, n_events, args.skip_export_hashes,
                              sibling_dir)
    write_json(output / 'identity.json', clean_json(identity))
    timings['identity_seconds'] = perf_counter() - t0
    summary = dict(stage=job['stage'], config=job, route=route, run_dir=str(run_dir),
                   reporting_events_scored=False, test_records_opened=False,
                   argv=sys.argv)
    if identity['status'] != 'ok':
        summary.update(status='identity_failed', timings=timings)
        write_json(output / 'SUMMARY.json', clean_json(summary))
        return 1

    t0 = perf_counter()
    events = [load_event(route_dir, i) for i in range(n_events)]
    _, _, half, _ = assign_strata(events)
    calibration = [i for i in range(n_events) if half[i] == 'val_calibration']
    reporting = [i for i in range(n_events) if half[i] == 'val_reporting']
    timings['load_seconds'] = perf_counter() - t0

    t0 = perf_counter()
    e0 = pooled_e0(events, calibration)
    bounds = distance_bounds(events, calibration, space)
    median_w = float(np.median(np.concatenate(
        [event_weights(events[i], weight, e0) for i in calibration])))
    timings['bounds_seconds'] = perf_counter() - t0

    frozen = dict(FROZEN_READOUT[route])
    frozen['params'], frozen_source = frozen_parameters(
        route, identity, args.skip_export_hashes)
    global _WORKER_METHOD
    _WORKER_METHOD = args.native
    reset_worker_events()
    pts_job = [event_points(events[i], space) for i in calibration]
    wts_job = [event_weights(events[i], weight, e0) for i in calibration]
    stats_inputs = [events[i] for i in calibration]
    register_worker_events((space, weight), pts_job, wts_job)
    if (frozen['space'], frozen['weight']) != (space, weight):
        frozen['points'] = [event_points(events[i], frozen['space'])
                            for i in calibration]
        frozen['weights'] = [event_weights(events[i], frozen['weight'], e0)
                             for i in calibration]
        register_worker_events((frozen['space'], frozen['weight']),
                               frozen['points'], frozen['weights'])

    workers = (args.workers if args.workers is not None
               else int(os.environ.get('NCPUS', os.cpu_count() or 1)))
    workers = max(1, workers)
    pool = (multiprocessing.get_context('fork').Pool(workers)
            if workers > 1 else None)
    rows = []
    t0 = perf_counter()
    try:
        result = search_readout(
            pts_job, wts_job, stats_inputs,
            sobol_trials(args.trials, bounds, median_w, kernel_name),
            kernel_name, frozen, ARCHIVED_GRID if kernel_name == 'flat' else (),
            pool, space=space, weight=weight)
        methods = result['methods']
        rows = result['rows']
        selected = result['selected']
        if selected['best_ari'] is None or selected['best_f1'] is None:
            summary.update(status='no_valid_trials', timings=timings,
                           total_seconds=perf_counter() - started)
            write_json(output / 'SUMMARY.json', clean_json(summary))
            return 1
        front = pareto_front(result['candidates'])
        sensitivity = []
        trial_index = result['next_trial']
        for name, row in (('best_ari', selected['best_ari']),
                          ('best_f1', selected['best_f1'])):
            for spec in sensitivity_specs(row, kernel_name):
                metrics, seconds = result['evaluate'](spec['kernel'],
                                                      spec['params'])
                srow = trial_row(trial_index, 'sensitivity', space, weight,
                                 spec['kernel'], spec['params'], metrics,
                                 seconds, dict(selection=name,
                                               parameter=spec['parameter'],
                                               factor=spec['factor']))
                rows.append(srow)
                sensitivity.append(srow)
                trial_index += 1
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    timings['trials_seconds'] = perf_counter() - t0
    write_csv(output / 'trials.csv', rows)
    write_csv(output / 'sensitivity.csv', sensitivity)
    write_csv(output / 'pareto.csv', front)
    write_json(output / 'selected.json', clean_json(
        dict(job=job, best_ari=selected['best_ari'],
             best_f1=selected['best_f1'], frozen=result['frozen_row'],
             candidates=len(result['candidates']))))
    summary.update(status='ok', bounds=bounds, e0=e0, median_w=median_w,
                   frozen_parameters_source=frozen_source,
                   calibration_events=len(calibration),
                   reporting_events=len(reporting),
                   n_events=n_events, events_available=n_available,
                   native_method=sorted(methods), workers=workers,
                   trials=len(rows), sobol_trials=args.trials,
                   mean_trial_seconds=float(np.mean([r['seconds'] for r in rows])),
                   versions=version_block(),
                   max_events=args.max_events,
                   skip_export_hashes=bool(args.skip_export_hashes),
                   timings=timings, total_seconds=perf_counter() - started)
    write_json(output / 'SUMMARY.json', clean_json(summary))
    return 0


def run_merge_a(args):
    started = perf_counter()
    output = args.output
    if output.exists():
        raise FileExistsError('Choose a NEW output directory')
    output.mkdir(parents=True)
    rows = []
    for d in sorted(args.inputs, key=str):
        d = Path(d)
        sel = json.loads((d / 'selected.json').read_text())
        job = sel['job']
        if 'config_index' not in job:
            continue
        row = dict(config_index=job['config_index'], space=job['space'],
                   weight=job['weight'])
        for prefix, source in (('ari', sel['best_ari']), ('f1', sel['best_f1'])):
            for key in ('dc', 'rhoc', 'do', 'dm'):
                row[f'{prefix}_{key}'] = source[key]
            for key in ('mean_event_ari', 'matching_efficiency',
                        'matching_purity', 'f1'):
                row[f'{prefix}_{key}'] = source[key]
        for key in ('mean_event_ari', 'matching_efficiency',
                    'matching_purity', 'f1'):
            row[f'frozen_{key}'] = sel['frozen'][key]
        rows.append(row)
    rows.sort(key=lambda r: r['config_index'])
    write_csv(output / 'p1_stageA_summary.csv', rows)
    plan = stage_b_plan(rows, sorted(args.inputs, key=str))
    write_json(output / 'stage_b_plan.json', clean_json(plan))
    write_json(output / 'SUMMARY.json', clean_json(
        dict(status='ok', stage='merge-a', inputs=[str(d) for d in sorted(args.inputs, key=str)],
             configs=len(rows), stage_b_jobs=len(plan['jobs']),
             reporting_events_scored=False, test_records_opened=False,
             argv=sys.argv, versions=version_block(),
             total_seconds=perf_counter() - started)))
    return 0


def _setting_key(route, row):
    return (route, row['space'], row['weight'], row['kernel'],
            tuple(json.loads(row['kernel_params'])),
            row['dc'], row['rhoc'], row['do'], row['dm'])


def collect_settings(inputs):
    """Dedupe best_ari/best_f1 selections across all A and B job outputs."""
    settings = {}
    input_hashes = {}
    frozen_rows = {}
    for d in sorted(inputs, key=str):
        d = Path(d)
        sel_path = d / 'selected.json'
        input_hashes[str(d)] = sha256(sel_path)
        sel = json.loads(sel_path.read_text())
        route = sel['job']['route']
        frozen_rows.setdefault(route, sel['frozen'])
        for name in ('best_ari', 'best_f1'):
            row = sel[name]
            key = _setting_key(route, row)
            if key not in settings:
                settings[key] = dict(
                    route=route, space=row['space'], weight=row['weight'],
                    kernel=(row['kernel'], tuple(json.loads(row['kernel_params']))),
                    params=dict(dc=row['dc'], rhoc=row['rhoc'], do=row['do'],
                                dm=row['dm']), selections=[], sources=[], selection_records=[],
                    calibration={k: row[k] for k in
                                 ('mean_event_ari', 'ari_events',
                                  'matching_efficiency', 'matching_purity', 'f1',
                                  'reco_truth_ratio', 'rejected_lcs',
                                  'rejected_energy_fraction')})
            settings[key]['selections'].append(name)
            settings[key]['sources'].append(str(d))
            settings[key]['selection_records'].append(
                dict(stage=sel['job']['stage'], objective=name, source=str(d)))
    ordered = sorted(settings.values(),
                     key=lambda s: (s['route'], s['space'], s['weight'],
                                    s['kernel'][0], s['params']['dc'],
                                    s['params']['rhoc']))
    for index, setting in enumerate(ordered):
        setting['setting_id'] = f'setting_{index:02d}'
    return ordered, input_hashes, frozen_rows


def bootstrap_deltas(setting_stats, frozen_stats, draws=BOOTSTRAP_DRAWS):
    """Paired bootstrap of setting - frozen; one resample matrix, all stats."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(setting_stats)
    valid = np.array([s['ari'] is not None and f['ari'] is not None
                      for s, f in zip(setting_stats, frozen_stats)])
    ari_s = np.array([s['ari'] if s['ari'] is not None else np.nan
                      for s in setting_stats])
    ari_f = np.array([f['ari'] if f['ari'] is not None else np.nan
                      for f in frozen_stats])
    matched_s = np.array([s['matched_showers'] for s in setting_stats])
    matched_f = np.array([f['matched_showers'] for f in frozen_stats])
    truth = np.array([s['truth_showers'] for s in setting_stats])
    reco_s = np.array([s['reco_labelled'] for s in setting_stats])
    reco_f = np.array([f['reco_labelled'] for f in frozen_stats])
    exact_delta = (reco_s == truth).astype(int) - (reco_f == truth).astype(int)
    idx = rng.integers(0, n, size=(draws, n))
    rows = []

    def pooled(stats):
        matched = sum(s['matched_showers'] for s in stats)
        truth_total = sum(s['truth_showers'] for s in stats)
        reco = sum(s['reco_labelled'] for s in stats)
        eff = matched / truth_total if truth_total else None
        purity = matched / reco if reco else None
        f1 = (2 * eff * purity / (eff + purity)
              if eff is not None and purity is not None and eff + purity > 0 else None)
        return eff, purity, f1

    eff_s, pur_s, f1_s = pooled(setting_stats)
    eff_f, pur_f, f1_f = pooled(frozen_stats)
    ari_s_obs = (float(np.mean([s['ari'] for s, v in zip(setting_stats, valid) if v]))
                 if valid.any() else None)
    ari_f_obs = (float(np.mean([f['ari'] for f, v in zip(frozen_stats, valid) if v]))
                 if valid.any() else None)
    observed = dict(
        mean_event_ari=(ari_s_obs - ari_f_obs)
        if ari_s_obs is not None and ari_f_obs is not None else None,
        matching_efficiency=(eff_s - eff_f)
        if eff_s is not None and eff_f is not None else None,
        matching_purity=(pur_s - pur_f)
        if pur_s is not None and pur_f is not None else None,
        f1=(f1_s - f1_f) if f1_s is not None and f1_f is not None else None)

    observed['exact_count_rate'] = float(exact_delta.mean())

    def ratio(num, den):
        return np.divide(num, den, out=np.full(draws, np.nan), where=den > 0)

    sampled = valid[idx]
    count = sampled.sum(axis=1)
    ari_mean_s = ratio(np.where(valid, ari_s, 0.)[idx].sum(axis=1), count)
    ari_mean_f = ratio(np.where(valid, ari_f, 0.)[idx].sum(axis=1), count)
    truth_sum = truth[idx].sum(axis=1)
    eff_s_d = ratio(matched_s[idx].sum(axis=1), truth_sum)
    eff_f_d = ratio(matched_f[idx].sum(axis=1), truth_sum)
    pur_s_d = ratio(matched_s[idx].sum(axis=1), reco_s[idx].sum(axis=1))
    pur_f_d = ratio(matched_f[idx].sum(axis=1), reco_f[idx].sum(axis=1))
    denom_s, denom_f = eff_s_d + pur_s_d, eff_f_d + pur_f_d
    f1_s_d = np.divide(2 * eff_s_d * pur_s_d, denom_s,
                       out=np.full(draws, np.nan), where=denom_s > 0)
    f1_f_d = np.divide(2 * eff_f_d * pur_f_d, denom_f,
                       out=np.full(draws, np.nan), where=denom_f > 0)
    statistic_deltas = dict(mean_event_ari=ari_mean_s - ari_mean_f,
                            matching_efficiency=eff_s_d - eff_f_d,
                            matching_purity=pur_s_d - pur_f_d,
                            f1=f1_s_d - f1_f_d,
                            exact_count_rate=exact_delta[idx].mean(axis=1))
    for statistic in statistic_deltas:
        deltas = statistic_deltas[statistic]
        ok = np.isfinite(deltas)
        rows.append(dict(statistic=statistic, observed_delta=observed[statistic],
                         bootstrap_mean=float(np.mean(deltas[ok])) if ok.any() else None,
                         ci_lo=float(np.percentile(deltas[ok], 2.5)) if ok.any() else None,
                         ci_hi=float(np.percentile(deltas[ok], 97.5)) if ok.any() else None,
                         fraction_delta_le_zero=float((deltas[ok] <= 0).mean()) if ok.any() else None,
                         draws=draws, finite_draws=int(ok.sum()),
                         valid_ari_events=int(valid.sum())))
    return rows


def diag_category_rows(stats_by_setting):
    """Overall lcs category totals per setting from analyse_event outputs."""
    rows = []
    for setting, lcs in stats_by_setting.items():
        labelled = [r for r in lcs if r['category'] != 'unknown_truth']
        total = sum(r['energy'] for r in labelled)
        groups = {}
        for r in labelled:
            slot = groups.setdefault(r['category'], [0, 0.])
            slot[0] += 1
            slot[1] += r['energy']
        for category, (count, energy) in sorted(groups.items()):
            rows.append(dict(setting=setting, category=category, lcs=count,
                             energy=energy,
                             energy_fraction=energy / total if total else None))
    return rows


def run_final(args):
    started = perf_counter()
    timings = {}
    output = args.output
    if output.exists():
        raise FileExistsError('Choose a NEW output directory')
    output.mkdir(parents=True)
    settings, input_hashes, frozen_rows = collect_settings(args.inputs)
    if not settings:
        raise ValueError('No selected settings found in --inputs')
    routes = sorted({s['route'] for s in settings})
    run_dirs = {}
    for route in routes:
        if route == 'max_geo_recipe' and args.max_run_dir:
            run_dirs[route] = Path(args.max_run_dir).resolve()
        else:
            if not args.run_dir:
                raise ValueError('--run-dir is required for final mode')
            run_dirs[route] = Path(args.run_dir).resolve()

    workers = (args.workers if args.workers is not None
               else int(os.environ.get('NCPUS', os.cpu_count() or 1)))
    workers = max(1, workers)
    global _WORKER_METHOD
    _WORKER_METHOD = args.native
    reset_worker_events()
    methods = set()
    reporting_rows, summary_rows, mult_rows, boot_rows = [], [], [], []
    diag_lcs, parity_failed = {}, {}
    status = 'ok'
    summary = dict(stage='final', settings=len(settings), routes=routes,
                   pbs_job_id=os.environ.get("PBS_JOBID"),
                   input_selected_sha256=input_hashes, counterfactual_repairs_enabled=False,
                   reporting_events_scored=True, test_records_opened=False,
                   argv=sys.argv)

    # Pass 1: identity, event loading and worker payload for every route, so
    # the fork pool sees complete worker globals at creation.
    route_data = {}
    for route in routes:
        run_dir = run_dirs[route]
        sibling = None
        if route == 'max_geo_recipe':
            sibling = (Path(args.sibling_run_dir).resolve()
                       if args.sibling_run_dir
                       else (args.run_dir.resolve() if args.run_dir
                             and args.run_dir.resolve() != run_dir else None))
        route_dir = run_dir / ROUTE_DIRS[route]
        n_available = len(sorted(route_dir.glob('event_*.npz')))
        n_events = min(n_available, args.max_events) if args.max_events else n_available
        if n_events < 1:
            raise ValueError(f'No exported events under {route_dir}')
        t0 = perf_counter()
        identity = route_identity(route, run_dir, n_events,
                                  args.skip_export_hashes, sibling)
        write_json(output / f'identity_{route}.json', clean_json(identity))
        timings[f'identity_{route}_seconds'] = perf_counter() - t0
        if identity['status'] != 'ok':
            summary.update(status='identity_failed', route=route,
                           timings=timings)
            write_json(output / 'SUMMARY.json', clean_json(summary))
            return 1
        events = [load_event(route_dir, i) for i in range(n_events)]
        multiplicity, _, half, ids = assign_strata(events)
        calibration = [i for i in range(n_events) if half[i] == 'val_calibration']
        reporting = [i for i in range(n_events) if half[i] == 'val_reporting']
        e0 = pooled_e0(events, calibration)
        needed = {(s['space'], s['weight'])
                  for s in settings if s['route'] == route}
        frozen = dict(FROZEN_READOUT[route])
        frozen['params'], frozen_source = frozen_parameters(
            route, identity, args.skip_export_hashes)
        needed.add((frozen['space'], frozen['weight']))
        for sp, wt in needed:
            register_worker_events(
                (route, sp, wt),
                [event_points(events[i], sp) for i in range(n_events)],
                [event_weights(events[i], wt, e0) for i in range(n_events)])
        route_data[route] = dict(events=events, multiplicity=multiplicity,
                                 ids=ids, calibration=calibration,
                                 reporting=reporting, n_events=n_events,
                                 frozen=frozen,
                                 frozen_parameters_source=frozen_source)

    pool = (multiprocessing.get_context('fork').Pool(workers)
            if workers > 1 else None)
    try:
        for route in routes:
            data = route_data[route]
            events = data['events']
            reporting = data['reporting']
            multiplicity, ids = data['multiplicity'], data['ids']
            frozen = data['frozen']

            t0 = perf_counter()
            scope = (route, frozen['space'], frozen['weight'])
            frozen_labels, used = evaluate_labels(
                range(data['n_events']), scope, frozen['params'],
                frozen['kernel'], pool)
            methods.update(used)
            frozen_stats = [event_stat(frozen_labels[i], events[i])
                            for i in range(data['n_events'])]
            frozen_all = pooled_metrics(frozen_stats)
            check_replay = (route in ARCHIVED_MEAN_EVENT_ARI
                            and not args.skip_export_hashes
                            and args.max_events is None)
            expected = ARCHIVED_MEAN_EVENT_ARI[route]
            ari_match = (frozen_all['mean_event_ari'] is not None
                         and abs(frozen_all['mean_event_ari']
                                 - expected) <= ARI_ATOL)
            replay = dict(mean_event_ari=frozen_all['mean_event_ari'],
                          expected_mean_event_ari=expected,
                          ari_atol=ARI_ATOL, checked=check_replay,
                          match=ari_match if check_replay else None)
            timings[f'frozen_{route}_seconds'] = perf_counter() - t0
            if check_replay and not ari_match:
                summary.update(status='replay_mismatch',
                               historical_replay=replay, timings=timings)
                write_json(output / 'SUMMARY.json', clean_json(summary))
                return 1
            summary.setdefault('historical_replay', {})[route] = replay
            summary.setdefault('frozen_parameters_source',
                               {})[route] = data['frozen_parameters_source']

            frozen_rep = [frozen_stats[i] for i in reporting]
            frozen_report = pooled_metrics(frozen_rep)
            frow = dict(route=route, setting='frozen', selections='archived',
                        space=frozen['space'], weight=frozen['weight'],
                        kernel=frozen['kernel'][0],
                        kernel_params=json.dumps(list(frozen['kernel'][1])),
                        **{k: frozen['params'][k] for k in ('dc', 'rhoc', 'do', 'dm')})
            frozen_calib = frozen_rows.get(route) or {}
            for key in ('mean_event_ari', 'matching_efficiency',
                        'matching_purity', 'f1'):
                frow[f'calibration_{key}'] = frozen_calib.get(key)
            for key in ('mean_event_ari', 'ari_events', 'matching_efficiency',
                        'matching_purity', 'f1', 'reco_truth_ratio',
                        'rejected_lcs', 'rejected_energy_fraction', 'exact_count_rate'):
                frow[f'reporting_{key}'] = frozen_report[key]
            summary_rows.append(frow)

            def report_event_rows(setting_name, stat_rows):
                rows = []
                for i, stat in zip(reporting, stat_rows):
                    run, lumi, number = ids[i]
                    eff, pur = stat['matching_efficiency'], stat['matching_purity']
                    rows.append(dict(
                        route=route, setting=setting_name, event_index=i,
                        run=run, luminosityBlock=lumi, event=number,
                        truth_multiplicity=multiplicity[i], ari=stat['ari'],
                        matching_efficiency=eff, matching_purity=pur,
                        f1=(2 * eff * pur / (eff + pur)
                            if eff is not None and pur is not None and eff + pur > 0
                            else None),
                        matched_showers=stat['matched_showers'],
                        truth_showers=stat['truth_showers'],
                        reco_labelled=stat['reco_labelled'],
                        exact_count=stat['reco_labelled'] == stat['truth_showers'],
                        reco_truth_ratio=stat['reco_truth_ratio'],
                        rejected_lcs=stat['rejected_lcs'],
                        rejected_energy=stat['rejected_energy'],
                        rejected_energy_fraction=(
                            stat['rejected_energy'] / stat['total_energy']
                            if stat['total_energy'] else None)))
                return rows

            reporting_rows += report_event_rows('frozen', frozen_rep)

            def mult_breakdown(setting_name, stat_rows):
                rows = []
                groups = {}
                for i, stat in zip(reporting, stat_rows):
                    groups.setdefault(multiplicity[i], []).append(stat)
                for mult, members in sorted(groups.items()):
                    pooled = pooled_metrics(members)
                    rows.append(dict(route=route, setting=setting_name,
                                     truth_multiplicity=mult,
                                     events=len(members), **pooled))
                return rows

            mult_rows += mult_breakdown('frozen', frozen_rep)

            for s in [x for x in settings if x['route'] == route]:
                t0 = perf_counter()
                labels, used = evaluate_labels(
                    reporting, (route, s['space'], s['weight']), s['params'],
                    s['kernel'], pool)
                methods.update(used)
                timings.setdefault('settings_seconds', 0.)
                timings['settings_seconds'] += perf_counter() - t0
                stats = [event_stat(labels[k], events[i])
                         for k, i in enumerate(reporting)]
                report = pooled_metrics(stats)
                srow = dict(route=route, setting=s['setting_id'],
                            selections='+'.join(sorted(set(s['selections']))),
                            space=s['space'], weight=s['weight'],
                            kernel=s['kernel'][0],
                            kernel_params=json.dumps(list(s['kernel'][1])),
                            **{k: s['params'][k] for k in ('dc', 'rhoc', 'do', 'dm')})
                for key in ('mean_event_ari', 'matching_efficiency',
                            'matching_purity', 'f1'):
                    srow[f'calibration_{key}'] = s['calibration'][key]
                for key in ('mean_event_ari', 'ari_events',
                            'matching_efficiency', 'matching_purity', 'f1',
                            'reco_truth_ratio', 'rejected_lcs',
                            'rejected_energy_fraction', 'exact_count_rate'):
                    srow[f'reporting_{key}'] = report[key]
                summary_rows.append(srow)
                reporting_rows += report_event_rows(s['setting_id'], stats)
                mult_rows += mult_breakdown(s['setting_id'], stats)
                for brow in bootstrap_deltas(stats, frozen_rep):
                    boot_rows.append(dict(route=route, setting=s['setting_id'],
                                          space=s['space'], weight=s['weight'],
                                          kernel=s['kernel'][0], **brow))

            if route == 'transformer_clue':
                candidates = [s for s in settings
                              if s['route'] == route
                              and s['calibration']['mean_event_ari'] is not None]
                diagnostics = {"frozen": frozen}
                for stage in ('A', 'B', 'B2'):
                    for objective, metric in (('best_ari', 'mean_event_ari'), ('best_f1', 'f1')):
                        eligible = [spec for spec in candidates
                                    if spec['calibration'][metric] is not None
                                    and any(record['stage'] == stage
                                            and record['objective'] == objective
                                            for record in spec['selection_records'])]
                        if eligible:
                            spec = max(eligible, key=lambda x: x['calibration'][metric])
                            diagnostics[spec['setting_id']] = spec
                for name, spec in diagnostics.items():
                    if spec is None:
                        continue
                    sp, wt = spec['space'], spec['weight']
                    kernel = spec['kernel']
                    params = spec['params']
                    lcs, failed = {}, []
                    for i in reporting:
                        points, weights = _WORKER_EVENTS[(route, sp, wt)][i]
                        res = reference_clue(points, weights, params['dc'],
                                             params['rhoc'], params['do'],
                                             params['dm'], kernel=kernel)
                        labels, how = native_labels(points, weights, params['dc'],
                                                    params['rhoc'], params['do'],
                                                    params['dm'],
                                                    method=args.native,
                                                    kernel=kernel)
                        methods.add(how)
                        if not partitions_equal(res, labels)['equal']:
                            failed.append(i)
                            continue
                        out = analyse_event(points, weights,
                                            np.asarray(events[i]['truth'],
                                                       dtype=np.int64),
                                            np.asarray(events[i]['energy'],
                                                       dtype=np.float64),
                                            params['dc'], params['rhoc'],
                                            params['do'], params['dm'],
                                            result=res, categories_only=True)
                        lcs[i] = diag_category_rows({name: out['lcs']})
                    diag_lcs[name] = lcs
                    parity_failed[name] = failed
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    write_csv(output / 'p1_summary.csv', summary_rows)
    write_csv(output / 'reporting_events.csv', reporting_rows)
    write_csv(output / 'by_multiplicity.csv', mult_rows)
    if boot_rows:
        write_csv(output / 'bootstrap.csv', boot_rows)
    common = sorted(set.intersection(*(set(rows) for rows in diag_lcs.values()))) if diag_lcs else []
    diag_rows = []
    for name, events in diag_lcs.items():
        groups = {}
        for index in common:
            for row in events[index]:
                count, energy = groups.setdefault(row['category'], [0, 0.])
                groups[row['category']] = [count + row['lcs'], energy + row['energy']]
        total = sum(v[1] for v in groups.values())
        for category, (count, energy) in sorted(groups.items()):
            diag_rows.append(dict(setting=name, category=category, lcs=count, energy=energy,
                                  energy_fraction=energy / total if total else None,
                                  common_parity_events=len(common)))
    if diag_rows:
        write_csv(output / 'diag_category_totals.csv', diag_rows)
        fractions = {(r['setting'], r['category']): r['energy_fraction'] for r in diag_rows}
        categories = sorted({r['category'] for r in diag_rows})
        shifts = []
        for setting in diag_lcs:
            if setting == 'frozen':
                continue
            for category in categories:
                frozen_fraction = fractions.get(('frozen', category), 0.)
                setting_fraction = fractions.get((setting, category), 0.)
                shifts.append(dict(setting=setting, category=category,
                                   frozen_fraction=frozen_fraction, setting_fraction=setting_fraction,
                                   shift=(setting_fraction - frozen_fraction
                                          if setting_fraction is not None and frozen_fraction is not None
                                          else None), common_parity_events=len(common)))
        write_csv(output / 'diag_category_shift.csv', shifts)
    summary.update(status=status, native_method=sorted(methods),
                   workers=workers, versions=version_block(),
                   max_events=args.max_events,
                   skip_export_hashes=bool(args.skip_export_hashes),
                   diag_parity_failed=parity_failed, diag_common_parity_events=len(common),
                   timings=timings, total_seconds=perf_counter() - started)
    write_json(output / 'SUMMARY.json', clean_json(summary))
    write_json(output / 'REPORTING.json', clean_json(
        dict(status=status,
             settings=[dict(setting_id=s['setting_id'], route=s['route'],
                            space=s['space'], weight=s['weight'],
                            kernel=list(s['kernel']), params=s['params'],
                            selections=s['selections'], sources=s['sources'],
                            selection_records=s['selection_records'],
                            calibration=s['calibration'])
                       for s in settings],
             input_selected_sha256=input_hashes,
             bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED),
             diag_parity_failed=parity_failed, diag_common_parity_events=len(common),
             counterfactual_repairs_enabled=False,
             historical_replay=summary.get('historical_replay'),
             reporting_events_scored=True, test_records_opened=False)))
    return 0


def run(args):
    if args.mode == 'tune':
        if args.run_dir is None:
            raise ValueError('--run-dir is required for tune mode')
        if args.stage == 'A':
            if args.config_index is None or not 0 <= args.config_index < 8:
                raise ValueError('--config-index in 0..7 is required for stage A')
            job = dict(stage='A', config_index=args.config_index,
                       route='transformer_clue',
                       space=SPACES[args.config_index // 4],
                       weight=WEIGHTS[args.config_index % 4], kernel='flat')
            return run_tune(args, job, args.run_dir, None)
        plan_path = args.stage_b_plan
        if plan_path is None or not Path(plan_path).is_file():
            raise ValueError('--stage-b-plan is required for stage B')
        if args.job_index is None:
            raise ValueError('--job-index is required for stage B')
        plan = json.loads(Path(plan_path).read_text())
        try:
            job = dict(plan['jobs'][args.job_index], stage='B')
        except IndexError:
            raise ValueError(f'--job-index {args.job_index} outside stage_b_plan '
                             f'({len(plan["jobs"])} jobs)') from None
        if job['route'] == 'max_geo_recipe':
            run_dir = Path(args.max_run_dir or args.run_dir)
            sibling = Path(args.sibling_run_dir or args.run_dir).resolve()
            if sibling == run_dir.resolve():
                sibling = None
        else:
            run_dir = Path(args.run_dir)
            sibling = None
        return run_tune(args, job, run_dir, sibling)
    if args.mode == 'merge-a':
        if not args.inputs:
            raise ValueError('--inputs is required for merge-a mode')
        return run_merge_a(args)
    if args.mode == 'final':
        if not args.inputs:
            raise ValueError('--inputs is required for final mode')
        return run_final(args)
    raise ValueError(f'Unknown mode {args.mode!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['tune', 'merge-a', 'final'],
                        required=True)
    parser.add_argument('--stage', choices=['A', 'B'], default='A')
    parser.add_argument('--config-index', type=int, default=None,
                        help='Stage-A config 0..7: space/weight combination')
    parser.add_argument('--stage-b-plan', type=Path, default=None,
                        help='stage_b_plan.json produced by merge-a')
    parser.add_argument('--job-index', type=int, default=None,
                        help='Stage-B plan job 0..5')
    parser.add_argument('--inputs', nargs='*', type=Path, default=[],
                        help='Job output directories for merge-a/final')
    parser.add_argument('--run-dir', type=Path, default=None,
                        help='Archived pure-and-controls directory (read-only)')
    parser.add_argument('--max-run-dir', type=Path, default=None,
                        help='Archived max-recipe directory (read-only)')
    parser.add_argument('--sibling-run-dir', type=Path, default=None,
                        help='pure-and-controls dir for max cross-route checks')
    parser.add_argument('--output', type=Path, required=True,
                        help='NEW output directory (must not exist)')
    parser.add_argument('--native', choices=['auto', 'wrapper', 'direct'],
                        default='auto', help='Native binding path (recorded)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Event-parallel workers (default $NCPUS or cpu count)')
    parser.add_argument('--trials', type=int, default=256,
                        help='Sobol trials per tuning job')
    parser.add_argument('--max-events', type=int, default=None,
                        help='Local smoke only: limit to the first N events')
    parser.add_argument('--skip-export-hashes', action='store_true',
                        help='Local smoke only: skip RUN.json/EXPORT/NPZ hash checks')
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    sys.exit(run(args))


if __name__ == '__main__':
    main()
