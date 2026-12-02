"""P0 pilot over the archived four-family 'pure-and-controls' cache.

Stages: provenance/identity, historical native replay over all exported events,
exact float32 reference parity, deterministic pilot stratification, and
truth-guided mechanism diagnostics with counterfactual repairs. Every stage
writes small CSV/JSON files into a NEW --output directory. Nothing outside
--run-dir is read; test records are never opened.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy

from clue_diagnostics import DELTA_KEYS, REPAIRS, analyse_event
from clue_reference import native_labels, partitions_equal, reference_clue
from io_utils import sha256, write_csv, write_json
from latent_diagnostics import clean_json
from metrics import event_metrics, normalize


def stable_seed(purpose, seed, event_id):
    """Identical to data.stable_seed, reimplemented so this CPU-only pilot does
    not import torch through data.py. Equality is covered by tests."""
    key = ":".join(map(str, (purpose, seed, *event_id)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")

ROUTES = ('transformer_clue', 'pure_clue', 'edgeconv_clue')
TRUTH_CUT, RECO_CUT = 0.7, 0.5
EXPECTED_MEAN_EVENT_ARI = 0.43407390018849373
ARCHIVED_TRANSFORMER_EVENTS = 1200
ARCHIVED_MANIFEST_SHA256 = 'bfa7a8e3554d45ef24fe7f7b5570c5e9a462aa89b2d7098e06f2755933a0b29b'
FROZEN_TRANSFORMER_PARAMETERS = dict(dc=0.08, rhoc=0.5, do=0.56, dm=0.24,
                                     metric='euclidean')
ARI_ATOL = 1e-9
NATIVE_VERIFIED_FIELDS = ('labels', 'rejection_mask', 'n_clusters',
                          'one_reference_seed_per_cluster')
REFERENCE_ONLY_FIELDS = ('rho', 'delta', 'parent',
                         'per_point_seed_and_root_identity')


def load_event(route_dir, index):
    with np.load(route_dir / f'event_{index:05d}.npz') as data:
        return {key: data[key] for key in data.files}


def identity_stage(run_dir, route, n_events, skip_export):
    """Hash/provenance checks plus per-NPZ cross-route identity."""
    checks = []
    export = None
    manifest_sha256 = None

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
            manifest_sha256 = sha256(manifest) if manifest.is_file() else None
            check('manifest.json.gz sha256', manifest.is_file()
                  and manifest_sha256 == run_json.get('reference_manifest_sha256'))
            export_path = run_dir / route / 'EXPORT.json'
            check('EXPORT.json sha256', export_path.is_file()
                  and sha256(export_path) == artifacts.get(f'{route}/EXPORT.json'))
            if export_path.is_file():
                export = json.loads(export_path.read_text())
                check('EXPORT split', export.get('split') == 'val')
                check('EXPORT lc_cap', export.get('lc_cap') == 0)
                if route == 'transformer_clue':
                    check('EXPORT parameters',
                          export.get('parameters') == FROZEN_TRANSFORMER_PARAMETERS,
                          json.dumps(export.get('parameters')))
    else:
        checks.append(dict(check='export_hashes', ok=True,
                           detail='skipped for local smoke (--skip-export-hashes)'))

    available = [r for r in ROUTES if (run_dir / r).is_dir()]
    check('route directory exists', (run_dir / route).is_dir(), route)
    identity_failures = []
    for i in range(n_events):
        try:
            event = load_event(run_dir / route, i)
        except Exception as exc:
            identity_failures.append(f'{route}/event_{i:05d}: {exc}')
            continue
        if export is not None:
            entry = export['files'][i]
            same_file = entry['file'] == f'event_{i:05d}.npz'
            check_npz = sha256(run_dir / route / entry['file']) == entry['sha256']
            checks.append(dict(check=f'npz sha256 event_{i:05d}', ok=bool(same_file and check_npz)))
            checks.append(dict(check=f'npz entry event_{i:05d}',
                               ok=bool(list(event['event_id']) == list(entry['entry']['event_id'])
                                       and list(event['selected_indices']) == list(entry['entry']['selected_indices']))))
        if route == 'pure_clue':
            ok = bool(np.array_equal(event['clustering_points'], event['raw']))
        else:
            ok = bool(np.allclose(event['clustering_points'], normalize(event['raw']),
                                  rtol=0., atol=1e-6))
        if not ok:
            identity_failures.append(f'{route}/event_{i:05d}: clustering_points mismatch')
        for other in available:
            if other == route:
                continue
            try:
                sibling = load_event(run_dir / other, i)
            except Exception as exc:
                identity_failures.append(f'{other}/event_{i:05d}: {exc}')
                continue
            for key in ('event_id', 'selected_indices', 'truth', 'energy'):
                if not np.array_equal(event[key], sibling[key]):
                    identity_failures.append(f'event_{i:05d}: {key} differs {route} vs {other}')
    check('npz cross-route identity', not identity_failures,
          '; '.join(identity_failures[:10]))
    ok = all(c['ok'] for c in checks)
    parameters = (export['parameters'] if export is not None
                  else (FROZEN_TRANSFORMER_PARAMETERS if route == 'transformer_clue' else None))
    result = dict(status='ok' if ok else 'failed', checks=checks,
                  skip_export_hashes=bool(skip_export),
                  manifest_sha256=manifest_sha256,
                  checkpoint_sha256=(export or {}).get('timing', {}).get('checkpoint_sha256'),
                  parameters=parameters, available_routes=available)
    return result


def _archive_expected_ari(route, n_events, n_available, manifest_sha256):
    if (route == 'transformer_clue' and n_events == n_available == ARCHIVED_TRANSFORMER_EVENTS
            and manifest_sha256 == ARCHIVED_MANIFEST_SHA256):
        return EXPECTED_MEAN_EVENT_ARI
    return None


def replay_stage(events, params, method, *, archive_expected_ari=None):
    """Compare native and stored partitions and ARI on the same events."""
    rows, native = [], []
    used = set()
    for i, event in enumerate(events):
        labels, how = native_labels(event['clustering_points'], event['energy'],
                                    params['dc'], params['rhoc'], params['do'],
                                    params['dm'], method=method)
        used.add(how)
        native.append(labels)
        same = partitions_equal(labels, event['reco'])
        ari_native = event_metrics(labels, event['truth'], event['energy'],
                                   TRUTH_CUT, RECO_CUT)['ari']
        ari_stored = event_metrics(event['reco'], event['truth'], event['energy'],
                                   TRUTH_CUT, RECO_CUT)['ari']
        run, lumi, number = (int(v) for v in event['event_id'])
        rows.append(dict(event_index=i, run=run, luminosityBlock=lumi,
                         event=number, mask_equal=same['mask_equal'],
                         bijective=same['bijective'], equal=same['equal'],
                         ari_native=ari_native, ari_stored=ari_stored))
    aris = [r['ari_native'] for r in rows if r['ari_native'] is not None]
    stored_aris = [r['ari_stored'] for r in rows if r['ari_stored'] is not None]
    mean_ari = float(np.mean(aris)) if aris else None
    mean_stored_ari = float(np.mean(stored_aris)) if stored_aris else None
    all_equal = bool(rows) and all(r['equal'] for r in rows)
    ari_match = mean_ari == mean_stored_ari or (
        mean_ari is not None and mean_stored_ari is not None
        and abs(mean_ari - mean_stored_ari) <= ARI_ATOL)
    archive_match = None
    if archive_expected_ari is not None:
        archive_match = mean_ari is not None and abs(mean_ari - archive_expected_ari) <= ARI_ATOL
    passed = all_equal and ari_match and archive_match is not False
    summary = dict(status='match' if passed else 'mismatch',
                   native_method=sorted(used), events=len(rows),
                   partitions_equal_events=int(sum(r['equal'] for r in rows)),
                   ari_events=len(aris), mean_event_ari=mean_ari,
                   expected_mean_event_ari=mean_stored_ari,
                   archive_expected_mean_event_ari=archive_expected_ari,
                   archive_ari_match=archive_match,
                   ari_atol=ARI_ATOL, ari_match=ari_match,
                   all_partitions_equal=all_equal)
    return rows, summary, native


def parity_stage(events, params, native):
    """Exact reference vs native partitions; native-verified vs reference-only fields."""
    rows, results = [], []
    for i, event in enumerate(events):
        res = reference_clue(event['clustering_points'], event['energy'],
                             params['dc'], params['rhoc'], params['do'], params['dm'])
        results.append(res)
        same = partitions_equal(res, native[i])
        n_native = len(np.unique(native[i][native[i] >= 0]))
        n_seeds = int(res['is_seed'].sum())
        one_seed = True
        for c in np.unique(native[i][native[i] >= 0]):
            if int(res['is_seed'][native[i] == c].sum()) != 1:
                one_seed = False
        run, lumi, number = (int(v) for v in event['event_id'])
        rows.append(dict(event_index=i, run=run, luminosityBlock=lumi, event=number,
                         mask_equal=same['mask_equal'], bijective=same['bijective'],
                         equal=same['equal'], native_clusters=n_native,
                         reference_seeds=n_seeds,
                         cluster_count_match=n_native == n_seeds,
                         one_seed_per_cluster=one_seed,
                         near_tie_rho_pairs=res['near_tie']['rho_pairs'],
                         near_tie_rhoc=res['near_tie']['rhoc']))
    summary = dict(events=len(rows),
                   exact_parity_events=int(sum(r['equal'] for r in rows)),
                   failed_events=[r['event_index'] for r in rows if not r['equal']],
                   near_tie_rho_pairs_total=int(sum(r['near_tie_rho_pairs'] for r in rows)),
                   near_tie_rhoc_total=int(sum(r['near_tie_rhoc'] for r in rows)),
                   native_verified_fields=list(NATIVE_VERIFIED_FIELDS),
                   reference_only_fields=list(REFERENCE_ONLY_FIELDS))
    return rows, summary, results


def assign_strata(events):
    """Truth multiplicity x LC-count tercile plus calibration/reporting halves."""
    n = len(events)
    multiplicity = [len(np.unique(e['truth'][e['truth'] >= 0])) for e in events]
    lc = [len(e['truth']) for e in events]
    ids = [tuple(int(v) for v in e['event_id']) for e in events]
    by_size = sorted(range(n), key=lambda i: (lc[i], ids[i]))
    tercile = [0] * n
    for rank, i in enumerate(by_size):
        tercile[i] = min(2, 3 * rank // n)
    by_half = sorted(range(n), key=lambda i: (
        stable_seed('readout-calibration-v1', 42, ids[i]), ids[i]))
    half = ['val_reporting'] * n
    for i in by_half[:n // 2]:
        half[i] = 'val_calibration'
    return multiplicity, tercile, half, ids


def pilot_selection(events, ids, multiplicity, tercile, per_stratum, seed):
    n = len(events)
    selected = [False] * n
    strata = {}
    for i in range(n):
        strata.setdefault((multiplicity[i], tercile[i]), []).append(i)
    for members in strata.values():
        members.sort(key=lambda i: (stable_seed('clue-p0-pilot-v1', seed, ids[i]), ids[i]))
        for i in members[:per_stratum]:
            selected[i] = True
    return selected


def aggregate_categories(lcs_rows, key):
    groups = {}
    for row in lcs_rows:
        if row['category'] == 'unknown_truth':
            continue
        groups.setdefault((row[key], row['category']), [0, 0.0])
        groups[(row[key], row['category'])][0] += 1
        groups[(row[key], row['category'])][1] += row['energy']
    totals = {}
    for (group, _cat), (count, energy) in groups.items():
        totals[group] = totals.get(group, 0.0) + energy
    rows = []
    for (group, category), (count, energy) in sorted(groups.items()):
        rows.append(dict(group=group, category=category, lcs=count,
                         energy=energy,
                         energy_fraction=energy / totals[group] if totals[group] else None))
    return rows


def diagnostics_stage(events, target, ids, multiplicity, tercile, half, params,
                      results, output):
    diag_events, showers, links, lcs, reco_rows, repair_rows = [], [], [], [], [], []
    parity_failed = []
    for i in range(len(events)):
        if not target[i]:
            continue
        if not results[i]['parity_equal']:
            parity_failed.append(i)
            continue
        event = events[i]
        out = analyse_event(event['clustering_points'], event['energy'],
                            event['truth'], event['energy'], params['dc'],
                            params['rhoc'], params['do'], params['dm'],
                            result=results[i]['reference'])
        run, lumi, number = ids[i]
        base = dict(event_index=i, run=run, luminosityBlock=lumi, event=number,
                    half=half[i], truth_multiplicity=multiplicity[i],
                    lc_tercile=tercile[i])
        row = dict(base, **out['event'])
        row.update({f'metric_{k}': v for k, v in out['metrics'].items()})
        diag_events.append(row)
        showers.extend(dict(base, **r) for r in out['showers'])
        links.extend(dict(base, **r) for r in out['links'])
        reco_rows.extend(dict(base, **r) for r in out['reco'])
        lcs.extend(dict(base, **r) for r in out['lcs'])
        for kind in REPAIRS:
            rep = out['repairs'][kind]
            entry = dict(base, repair=kind)
            for key in DELTA_KEYS:
                entry[f'original_{key}'] = out['metrics'][key]
                entry[f'repaired_{key}'] = rep['metrics'][key]
                entry[f'delta_{key}'] = rep['deltas'][key]
            repair_rows.append(entry)

    category_rows = []
    for scope, key in (('half', 'half'), ('truth_multiplicity', 'truth_multiplicity'),
                       ('lc_tercile', 'lc_tercile')):
        for row in aggregate_categories(lcs, key):
            category_rows.append(dict(scope=scope, **row))
    labelled = [r for r in lcs if r['category'] != 'unknown_truth']
    total_e = sum(r['energy'] for r in labelled)
    overall = {}
    for r in labelled:
        slot = overall.setdefault(r['category'], [0, 0.0])
        slot[0] += 1
        slot[1] += r['energy']
    for category, (count, energy) in sorted(overall.items()):
        category_rows.append(dict(scope='overall', group='all', category=category,
                                  lcs=count, energy=energy,
                                  energy_fraction=energy / total_e if total_e else None))

    repair_by_half = []
    for name in ('val_calibration', 'val_reporting'):
        subset = [r for r in repair_rows if r['half'] == name]
        for kind in REPAIRS:
            part = [r for r in subset if r['repair'] == kind]
            row = dict(half=name, repair=kind, events=len(part))
            for key in DELTA_KEYS:
                vals = [r[f'delta_{key}'] for r in part if r[f'delta_{key}'] is not None]
                row[f'mean_delta_{key}'] = float(np.mean(vals)) if vals else None
            repair_by_half.append(row)

    if diag_events:
        write_csv(output / 'diag_events.csv', diag_events)
    if showers:
        write_csv(output / 'diag_showers.csv', showers)
    if links:
        write_csv(output / 'diag_links.csv', links)
    if lcs:
        write_csv(output / 'diag_lcs.csv', lcs)
    if reco_rows:
        write_csv(output / 'diag_reco.csv', reco_rows)
    if repair_rows:
        write_csv(output / 'repair_events.csv', repair_rows)
    if repair_by_half:
        write_csv(output / 'repair_by_half.csv', repair_by_half)
    if category_rows:
        write_csv(output / 'category_totals.csv', category_rows)
    return dict(events_diagnosed=len(diag_events),
                parity_failed_excluded=parity_failed,
                category_totals_rows=len(category_rows))


def run(args):
    started = perf_counter()
    timings = {}
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    if args.output.exists():
        raise FileExistsError('Choose a NEW output directory')
    args.output.mkdir(parents=True)
    output = args.output
    route_dir = run_dir / args.route

    t0 = perf_counter()
    n_available = len(sorted(route_dir.glob('event_*.npz'))) if route_dir.is_dir() else 0
    n_events = min(n_available, args.max_events) if args.max_events else n_available
    if n_events < 1:
        raise ValueError('No exported events found under the route directory')
    identity = identity_stage(run_dir, args.route, n_events, args.skip_export_hashes)
    write_json(output / 'identity.json', clean_json(identity))
    timings['identity_seconds'] = perf_counter() - t0
    summary = dict(status='ok', route=args.route, run_dir=str(run_dir),
                   events_available=n_available, events_used=n_events,
                   skip_export_hashes=bool(args.skip_export_hashes),
                   test_records_opened=False)

    if identity['status'] != 'ok':
        summary.update(status='identity_failed', timings=timings)
        write_json(output / 'SUMMARY.json', clean_json(summary))
        return 1
    params = identity['parameters']
    if params is None:
        summary.update(status='identity_failed',
                       detail='parameters unavailable without EXPORT.json for this route',
                       timings=timings)
        write_json(output / 'SUMMARY.json', clean_json(summary))
        return 1
    if params.get('metric', 'euclidean') != 'euclidean':
        raise ValueError('P0 reference implements the euclidean metric only')

    t0 = perf_counter()
    events = [load_event(route_dir, i) for i in range(n_events)]
    timings['load_seconds'] = perf_counter() - t0

    t0 = perf_counter()
    archive_expected_ari = _archive_expected_ari(args.route, n_events, n_available, identity['manifest_sha256'])
    replay_rows, replay_summary, native = replay_stage(
        events, params, args.native, archive_expected_ari=archive_expected_ari)
    write_csv(output / 'historical_replay_events.csv', replay_rows)
    write_json(output / 'historical_replay.json', clean_json(replay_summary))
    timings['historical_replay_seconds'] = perf_counter() - t0

    t0 = perf_counter()
    parity_rows, parity_summary, ref_results = parity_stage(events, params, native)
    write_csv(output / 'parity_events.csv', parity_rows)
    write_json(output / 'parity.json', clean_json(parity_summary))
    timings['reference_parity_seconds'] = perf_counter() - t0

    t0 = perf_counter()
    multiplicity, tercile, half, ids = assign_strata(events)
    selected = pilot_selection(events, ids, multiplicity, tercile,
                               args.per_stratum, args.seed)
    write_csv(output / 'pilot_selection.csv',
              [dict(event_index=i, run=ids[i][0], luminosityBlock=ids[i][1],
                    event=ids[i][2], half=half[i],
                    truth_multiplicity=multiplicity[i], lc_tercile=tercile[i],
                    lc_count=len(events[i]['truth']), pilot_selected=selected[i])
               for i in range(n_events)])
    timings['stratification_seconds'] = perf_counter() - t0

    t0 = perf_counter()
    for i, row in enumerate(parity_rows):
        ref_results[i] = dict(reference=ref_results[i], parity_equal=row['equal'])
    target = selected if args.diagnose == 'pilot' else [True] * n_events
    diag = diagnostics_stage(events, target, ids, multiplicity, tercile, half,
                             params, ref_results, output)
    timings['diagnostics_seconds'] = perf_counter() - t0

    replay_failed = replay_summary['status'] != 'match'
    status = 'replay_mismatch' if replay_failed else ('partial' if diag['parity_failed_excluded'] else 'ok')
    summary.update(status=status,
                   identity=identity['status'], replay=replay_summary['status'],
                   native_method=replay_summary['native_method'],
                   parity=parity_summary, diagnostics=diag,
                   checkpoint_sha256=identity['checkpoint_sha256'],
                   versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                                 python=sys.version.split()[0]),
                   native_verified_fields=list(NATIVE_VERIFIED_FIELDS),
                   reference_only_fields=list(REFERENCE_ONLY_FIELDS),
                   timings=timings, total_seconds=perf_counter() - started)
    write_json(output / 'SUMMARY.json', clean_json(summary))
    return int(replay_failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Archived pure-and-controls directory (read-only)')
    parser.add_argument('--output', type=Path, required=True,
                        help='NEW output directory (must not exist)')
    parser.add_argument('--route', default='transformer_clue', choices=ROUTES)
    parser.add_argument('--per-stratum', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--diagnose', choices=['pilot', 'all'], default='pilot')
    parser.add_argument('--max-events', type=int, default=None,
                        help='Local smoke only: limit to the first N events')
    parser.add_argument('--skip-export-hashes', action='store_true',
                        help='Local smoke only: skip RUN.json/EXPORT/NPZ hash checks')
    parser.add_argument('--native', choices=['auto', 'wrapper', 'direct'],
                        default='auto', help='Native binding path (recorded)')
    args = parser.parse_args()
    if args.per_stratum < 1:
        parser.error('--per-stratum must be positive')
    sys.exit(run(args))


if __name__ == '__main__':
    main()
