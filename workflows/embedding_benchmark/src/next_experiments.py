"""Controlled Transformer/EdgeConv experiments reusing the archived training loop.

Train/validation only: no test payloads opened. The legacy core remains unchanged.
New runs decouple initialization/order, LC selection, and evaluation seeds.
"""
import argparse
import gzip
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import sys
from time import perf_counter

import numpy as np
import scipy
import torch

from benchmark import configure_device
from advanced_experiments import ExperimentRun, load_experiment_model, make_encoder
from embedding_objectives import ObjectiveRun, objective_events, validate_objective, restore_completed_epoch
from clue_readout import clue
from data import batch_indices, collate, epoch_order, parse_event, scan_dataset, stable_seed
from evaluate import EvalConfig, score_partition, tune_threshold
from io_utils import read_manifest, sha256, write_csv, write_json
from latent_diagnostics import selected_sample
from metrics import build_linkage, cut_tree, event_metrics, normalize, partition_scores, summarize, sample_pairs, roc_auc
from models import ModelConfig
from train import TrainConfig, TrainingInterrupted
from run_diagnostics import diagnostic_indices, snapshot

HERE = Path(__file__).resolve().parent
CORE = ('train.py', 'models.py', 'data.py', 'evaluate.py', 'metrics.py', 'io_utils.py',
        'benchmark.py', 'latent_diagnostics.py', 'clue_readout.py', 'next_experiments.py',
        'advanced_experiments.py', 'embedding_objectives.py', 'run_diagnostics.py')


def provenance():
    return {'utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv,
            'source_sha256': {name: sha256(HERE / name) for name in CORE},
            'versions': {'torch': str(torch.__version__), 'numpy': np.__version__,
                         'scipy': scipy.__version__}, 'test_records_opened': False}


def validation_halves(events, seed=42):
    """Label-blind, stable raw-event-ID split; identical across models/caps/seeds."""
    if len(events) < 2:
        raise ValueError('Need at least two validation events')
    order = sorted(range(len(events)), key=lambda i: (
        stable_seed('readout-calibration-v1', seed, events[i].event_id), events[i].event_id))
    middle = len(order) // 2
    return sorted(order[:middle]), sorted(order[middle:])


def subset(values, indices):
    return [values[i] for i in indices]


@torch.inference_mode()
def infer_units(model, events, batch_size, device, check_stop, normalized=True):
    result = []
    for indices in batch_indices(np.arange(len(events)), batch_size):
        check_stop()
        batch = subset(events, indices)
        features, _, padding = collate(batch, device)
        z = model(features, padding).float().cpu().numpy()
        result.extend(normalize(value[:len(event.labels)]) if normalized else value[:len(event.labels)].copy()
                      for value, event in zip(z, batch))
    return result


def score_average(model, kind, events, entries, evaluation, pair_seed, device,
                  batch_size, output, check_stop, cache_context=None):
    units = infer_units(model, events, batch_size, device, check_stop, normalized=cache_context is None)
    cache_records = []
    if cache_context is not None:
        cache = output.parent / kind / 'validation_embeddings'
        cache.mkdir(exist_ok=False)
        for i, (event, entry) in enumerate(zip(events, entries)):
            check_stop()
            path = cache / f'event_{i:05d}.npz'
            # Reuse the full-validation evaluation inference; no extra GPU pass.
            np.savez_compressed(path, raw=units[i], features=event.features, energy=event.energy,
                truth=event.labels, selected_indices=np.asarray(entry['selected_indices']),
                event_id=np.asarray(event.event_id))
            cache_records.append(dict(file=path.name,sha256=sha256(path),manifest_val_index=i,
                event_id=list(event.event_id),record_sha256=entry['record_sha256']))
            units[i] = normalize(units[i])
    inferred = [(z, build_linkage(z)) for z in units]
    calibration, reporting = validation_halves(events)
    cutoff, sweep = tune_threshold(subset(events, calibration), subset(inferred, calibration),
                                   evaluation, check_stop)
    if cache_context is not None:
        write_json(cache / 'CACHE.json',dict(**cache_context,files=cache_records,
            calibration_indices=calibration,reporting_indices=reporting,frozen_cosine_cutoff=cutoff,
            inference_batch_size=batch_size,test_records_opened=False,
            scope='All development-validation LCs; selected best checkpoint; no test; raw float32 embeddings',
            features='x/300,y/300,z/300,log1p(E); physical XYZ can be reconstructed from features[:,:3]*300',
            unit_embeddings='derive from raw with metrics.normalize; not a separate trained projection'))
    write_csv(output / f'{kind}_cutoff_sweep.csv', sweep)
    rows = []
    for name, indices in [('val_calibration', calibration), ('val_reporting', reporting)]:
        scores, groups = score_partition(name, subset(entries, indices), subset(events, indices),
            {kind: subset(inferred, indices)}, {kind: cutoff}, evaluation, pair_seed, output, check_stop)
        rows.extend(scores)
        write_csv(output / f'{name}_{kind}_multiplicity.csv', groups)
    return {'threshold': cutoff, 'metrics': rows}


def train_experiment(args, check_stop):
    device = configure_device(args.device, args.cpu_threads)
    geometry = 'xyz' if args.geometry_bias else args.geometry_kind
    objective = dict(name=args.loss, temperature=args.temperature, delta_v=args.delta_v,
                     delta_d=args.delta_d, reg_weight=args.reg_weight, energy_weighted=args.energy_weighted)
    validate_objective(objective)
    policy = {'name': args.schedule, 'patience': args.plateau_patience, 'factor': args.plateau_factor,
              'min_delta': args.plateau_min_delta, 'min_lr': args.plateau_min_lr,
              'max_reductions': args.plateau_max_reductions,
              'monitor': 'full_validation_event_mean_'+args.loss, 'warmup': args.warmup}
    tc = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                     seed=args.train_seed, microbatch_size=args.microbatch_size,
                     milestone_every=20, warmup=args.warmup, temperature=args.temperature)
    config = {'mode': 'next_experiments', 'lc_cap': args.lc_cap,
              'data_dir': str(args.data_dir.resolve()), 'train': asdict(tc),
              'selection_seed': args.selection_seed, 'evaluation_seed': args.evaluation_seed,
              'schedule_policy': policy, 'objective': objective,
              'model_extensions': {kind: {'geometry': geometry if kind == 'transformer' else 'none', 'objective': objective} for kind in args.models},
              'features': ['x/300', 'y/300', 'z/300', 'log1p(E)'],
              'diagnostics': {'events': args.diagnostic_events, 'epochs': args.diagnostic_epochs,
                              'best_export': args.diagnostic_events > 0,
                              'export_all_validation_embeddings': args.export_val_embeddings},
              'evaluation': asdict(EvalConfig()),
              'models': {kind: asdict(ModelConfig(kind, output_dim=args.embedding_dim,
                  layers=args.layers, dropout=0., geometry_bias=geometry == 'xyz' and kind == 'transformer',
                  geometry_chunk_size=args.geometry_chunk_size))
                  for kind in args.models},
              'validation_policy': 'all validation loss selects checkpoint; half calibrates cutoff; half reports; development only',
              **provenance(), 'device': str(device),
              'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', config)
    events, manifest = scan_dataset(args.data_dir, args.lc_cap, args.selection_seed,
                                   {'train': args.train_events, 'val': args.val_events}, check_stop)
    # Optional frozen raw-record cohort, independent of cap and training seed.
    if args.reference_run:
        reference = read_manifest(args.reference_run / 'manifest.json.gz')
        if reference['file_splits'] != manifest['file_splits']:
            raise ValueError('Reference file split differs')
        for split in ('train', 'val'):
            keys = ('file', 'line_index', 'event_id', 'record_sha256', 'original_nodes')
            identities = lambda m: [{k: e[k] for k in keys} for e in m['events'][split]]
            if identities(reference) != identities(manifest):
                raise ValueError(f'Reference {split} raw cohort differs')
        config['reference_manifest_sha256'] = sha256(args.reference_run / 'manifest.json.gz')
        write_json(args.output / 'config.json', config)
    path = args.output / 'manifest.json.gz'
    write_json(path, manifest, compressed=True)
    digest = sha256(path)
    events = {split: objective_events(part, objective) for split,part in events.items()}
    diagnostics = diagnostic_indices(events['val'], args.diagnostic_events, args.evaluation_seed)
    if not all(any(e.has_positive for e in events[s]) for s in ('train', 'val')):
        raise ValueError('Training and validation both need positive anchors')
    orders = [epoch_order(len(events['train']), tc.seed, epoch) for epoch in range(1, tc.epochs + 1)]
    positives = np.array([e.has_positive for e in events['train']])
    planned = sum(bool(positives[ix].any()) for order in orders for ix in batch_indices(order, tc.batch_size))
    summary = {}
    for kind in args.models:
        # Single-model runs use independent reproducible initialization; legacy paired initialization is not claimed.
        torch.manual_seed(tc.seed)
        mc = ModelConfig(**config['models'][kind])
        extension = config['model_extensions'][kind]
        runner = ObjectiveRun(make_encoder(mc, extension).to(device), mc, tc, args.output / kind,
                               digest, device, planned, extension=extension, policy=policy, objective=objective)
        start_epoch=0
        if args.resume_from:
            start_epoch=restore_completed_epoch(runner,args.resume_from)
            write_json(args.output/'RESUME.json',{'checkpoint':str(args.resume_from.resolve()),
                       'sha256':sha256(args.resume_from),'completed_epoch':start_epoch,
                       'scope':'same horizon/policy; completed epochs only; source untouched'})
        for epoch, order in enumerate(orders, 1):
            if epoch<=start_epoch:continue
            if runner.should_stop:break
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            row = runner.train_epoch(epoch, order, events['train'], events['val'], check_stop)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            row.update({'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                        'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None})
            if diagnostics and (epoch in args.diagnostic_epochs or epoch == tc.epochs or runner.should_stop):
                diagnostic_output = args.output / kind / 'diagnostics' / f'epoch_{epoch:03d}'
                snapshot(runner.model, events['val'], manifest['events']['val'], diagnostics,
                    diagnostic_output, epoch=epoch, device=device, seed=args.evaluation_seed, check_stop=check_stop)
                row['diagnostic_seconds'] = json.loads((diagnostic_output / 'SNAPSHOT.json').read_text())['seconds']
            else:
                row['diagnostic_seconds'] = 0.
            write_csv(runner.output / 'loss_curve.csv', runner.curves)
            if runner.should_stop:
                break
        stopping = {'completed_epochs': runner.epoch, 'early_stopped': runner.should_stop,
                    'stop_reason': 'plateau_patience_after_reductions_or_lr_floor' if runner.should_stop else 'epoch_budget',
                    'final_lr': runner.optimizer.param_groups[0]['lr']}
        del runner
        model, checkpoint = load_experiment_model(args.output / kind / 'best.pt', kind, digest, config, device)
        evaluation = args.output / 'evaluation'
        evaluation.mkdir(exist_ok=True)
        summary[kind] = score_average(model, kind, events['val'], manifest['events']['val'],
            EvalConfig(), args.evaluation_seed, device, args.microbatch_size or args.batch_size,
            evaluation, check_stop, cache_context=dict(manifest_sha256=digest,
                config_sha256=sha256(args.output/'config.json'),checkpoint_sha256=sha256(args.output/kind/'best.pt'),
                checkpoint_epoch=checkpoint['epoch']) if args.export_val_embeddings else None)
        summary[kind]['checkpoint_epoch'] = checkpoint['epoch']
        summary[kind].update(stopping)
        if diagnostics:
            best_path = args.output / kind / 'best.pt'
            snapshot(model, events['val'], manifest['events']['val'], diagnostics,
                args.output / kind / 'diagnostics' / 'best', epoch=checkpoint['epoch'],
                device=device, seed=args.evaluation_seed, check_stop=check_stop,
                checkpoint={'file': str(best_path), 'sha256': sha256(best_path)},
                threshold=summary[kind]['threshold'])
        del model, checkpoint
    write_json(args.output / 'PASS.json', {'manifest_sha256': digest, 'models': summary,
               'test_records_opened': False, 'verification': 'training and validation evaluation completed'})


def grid_score(points, events, indices, parameters, weights, evaluation, check_stop):
    aris = []
    for i in indices:
        check_stop()
        labels = clue(points[i], weights[i], **parameters, min_cluster_size=evaluation.min_cluster_size)
        ari = partition_scores(labels, events[i].labels)['ari']
        if ari is not None:
            aris.append(ari)
    if not aris:
        raise ValueError('No labelled pairs in calibration split')
    return float(np.mean(aris))


def readout_experiment(args, check_stop):
    device = configure_device(args.device, args.cpu_threads)
    source = json.loads((args.source_run / 'config.json').read_text())
    manifest, sample = selected_sample(args.source_run, args.data_dir, 'val', args.events, 42)
    expected_selection_seed = source.get('selection_seed', source['train']['seed'])
    if manifest['lc_cap'] != source['lc_cap'] or manifest['selection_seed'] != expected_selection_seed:
        raise ValueError('Source config and training manifest differ')
    events = [e for e, _, _ in sample]
    if len({e.event_id for e in events}) != len(events):
        raise ValueError('Duplicate raw event identities')
    entries = [entry for _, entry, _ in sample]
    xyz = [p for _, _, p in sample]
    evaluation_indices = [entry['selected_indices'] for entry in entries]
    if args.evaluation_cap is not None:
        # Reload the same hashed raw records with a common evaluation LC policy.
        # This never changes the checkpoint's training manifest or historical outputs.
        events, xyz, evaluation_indices = reload_evaluation_population(args.data_dir, entries, args.evaluation_cap,
                                                                     manifest['selection_seed'], check_stop)
    calibration, reporting = validation_halves(events)
    args.output.mkdir(parents=True, exist_ok=False)
    digest = sha256(args.source_run / 'manifest.json.gz')
    evaluation = EvalConfig(**source['evaluation'])
    weights = [e.energy if args.weights == 'energy' else np.ones(len(e.labels)) for e in events]
    settings = {**provenance(), 'source_run': str(args.source_run.resolve()), 'manifest_sha256': digest,
        'sample_entries': entries, 'calibration_ids': [list(events[i].event_id) for i in calibration],
        'training_lc_cap': manifest['lc_cap'],
        'evaluation_lc_cap': manifest['lc_cap'] if args.evaluation_cap is None else args.evaluation_cap,
        'selection_seed': manifest['selection_seed'],
        'evaluation_selected_indices': evaluation_indices,
        'reporting_ids': [list(events[i].event_id) for i in reporting], 'weights': args.weights,
        'evaluation': asdict(evaluation),
        'interpretation': 'development validation split; source checkpoint may have used all validation for selection',
        'clue': 'flat inclusive-radius kernel; index tie break; cKDTree; Euclidean distance; CPU prototype',
        'physical': 'exploratory full-event XYZ in original input coordinate units, not layerwise hit CLUE',
        'timing': 'readout includes tree construction; excludes inference/transfer/normalization/I/O; no production latency claim',
        'checkpoint_sha256': {}, 'evaluation_seed': source.get('evaluation_seed',42),
        'grids': {'latent_dc': args.latent_dc, 'raw_dc': args.raw_dc,
            'euclidean_thresholds':args.euclidean_thresholds, 'physical_dc': args.physical_dc,
            'rhoc': args.rhoc, 'outlier_factor': args.outlier_factor, 'seed_factor': 1.}}
    write_json(args.output / 'settings.json', settings)
    all_summaries = []
    representations = {'physical_xyz': xyz}
    for kind in args.models:
        if kind not in source['models']:
            raise ValueError(f'No model {kind} in source configuration')
        checkpoint = args.source_run / kind / 'best.pt'
        settings['checkpoint_sha256'][kind] = sha256(checkpoint)
        model, _ = load_experiment_model(checkpoint, kind, digest, source, device)
        # Preserve original evaluation batching; batch-one EdgeConv differs in
        # archived caches. The batch size is explicit and recorded for reproduction.
        batch_size = args.inference_batch_size or source['train'].get('microbatch_size') or source['train']['batch_size']
        raw = infer_units(model, events, batch_size, device, check_stop, normalized=False)
        units = [normalize(z) for z in raw]
        del model
        representations[kind] = units
        representations[kind+'_raw'] = raw
        settings['inference_batch_size'] = batch_size
        all_summaries.append({'representation': kind, 'readout': 'cosine_average_linkage',
            **score_average_from_units(units, events, entries, evaluation, args.output, kind, check_stop,
                                       pair_seed=source.get('evaluation_seed',42))})
        all_summaries.append({'representation': kind+'_raw', 'readout': 'euclidean_average_linkage',
            **score_average_from_units(raw, events, entries, evaluation, args.output, kind+'_euclidean', check_stop,
                                       euclidean_thresholds=args.euclidean_thresholds,
                                       pair_seed=source.get('evaluation_seed',42))})
        if sha256(checkpoint) != settings['checkpoint_sha256'][kind]:
            raise ValueError('Source checkpoint changed during inference')
    write_json(args.output / 'settings.json', settings)
    for name, points in representations.items():
        grid = []
        distances = args.physical_dc if name == 'physical_xyz' else (args.raw_dc if name.endswith('_raw') else args.latent_dc)
        for dc in distances:
            for rhoc in args.rhoc:
                for outlier in args.outlier_factor:
                    parameters = {'dc': dc, 'rhoc': rhoc, 'seed_factor': 1., 'outlier_factor': outlier}
                    grid.append({**parameters, 'mean_event_ari': grid_score(points, events,
                        calibration, parameters, weights, evaluation, check_stop)})
        # Stable first-in-grid tie break; grid order is archived.
        winner = max(grid, key=lambda row: row['mean_event_ari'])
        parameters = {k: winner[k] for k in ('dc', 'rhoc', 'seed_factor', 'outlier_factor')}
        write_csv(args.output / f'{name}_clue_sweep.csv', grid)
        metrics = []
        for split, indices in [('val_calibration', calibration), ('val_reporting', reporting)]:
            rows = []
            for i in indices:
                check_stop()
                start = perf_counter()
                reco = clue(points[i], weights[i], **parameters, min_cluster_size=evaluation.min_cluster_size)
                elapsed = perf_counter() - start
                rows.append({'run': events[i].event_id[0], 'luminosityBlock': events[i].event_id[1],
                    'event': events[i].event_id[2], 'original_lcs': events[i].original_nodes,
                    'truth_showers_before_cap': events[i].original_truth_showers,
                    'readout_seconds': elapsed, **event_metrics(reco, events[i].labels, events[i].energy,
                        evaluation.truth_overlap_cut, evaluation.reco_overlap_cut)})
            write_csv(args.output / f'{split}_{name}_clue_events.csv', rows)
            metrics.append({'split': split, **summarize(rows, [(np.empty(0), np.empty(0)) for _ in rows]),
                'readout_p50_seconds': float(np.median([r['readout_seconds'] for r in rows])),
                'readout_p95_seconds': float(np.percentile([r['readout_seconds'] for r in rows], 95))})
        all_summaries.append({'representation': name, 'readout': 'clue_cpu_prototype',
                              'parameters': parameters, 'metrics': metrics})
    write_json(args.output / 'PASS.json', {'comparisons': all_summaries, 'test_records_opened': False})


def reload_evaluation_population(data_dir, entries, cap, seed, check_stop):
    wanted = {}
    for i, entry in enumerate(entries):
        wanted.setdefault(entry['file'], {})[entry['line_index']] = (i, entry)
    found = {}
    for filename, lines in wanted.items():
        with gzip.open(data_dir / filename, 'rb') as stream:
            for line_index, line in enumerate(stream):
                check_stop()
                if line_index in lines:
                    i, entry = lines[line_index]
                    if hashlib.sha256(line).hexdigest() != entry['record_sha256']:
                        raise ValueError('Raw evaluation record changed')
                    record = json.loads(line)
                    event, selected = parse_event(record, cap, seed)
                    if list(event.event_id) != entry['event_id']:
                        raise ValueError('Raw evaluation identity differs')
                    points = np.array([record['layer_clusters'][k] for k in ('x', 'y', 'z')]).T[selected]
                    found[i] = event, points, selected.tolist()
                if line_index >= max(lines):
                    break
    if len(found) != len(entries):
        raise ValueError('Missing evaluation records')
    return ([found[i][0] for i in range(len(entries))], [found[i][1] for i in range(len(entries))],
            [found[i][2] for i in range(len(entries))])


def score_average_from_units(units, events, entries, evaluation, output, kind, check_stop, euclidean_thresholds=None, pair_seed=42):
    if euclidean_thresholds is not None:
        from dataclasses import replace
        from scipy.cluster.hierarchy import linkage
        evaluation=replace(evaluation,thresholds=tuple(euclidean_thresholds))
        inferred=[(normalize(z),linkage(z,method='average',metric='euclidean') if len(z)>1 else None) for z in units]
    else:
        inferred = [(z, build_linkage(z)) for z in units]
    cal, report = validation_halves(events)
    threshold, sweep = tune_threshold(subset(events, cal), subset(inferred, cal), evaluation, check_stop)
    write_csv(output / f'{kind}_average_sweep.csv', sweep)
    metrics = []
    for split, indices in [('val_calibration', cal), ('val_reporting', report)]:
        rows, _ = score_partition(split, subset(entries, indices), subset(events, indices),
            {kind: subset(inferred, indices)}, {kind: threshold}, evaluation, pair_seed, output, check_stop)
        if euclidean_thresholds is not None:
            # The archived scorer explicitly reports cosine AUC. Add native
            # Euclidean AUC from exactly the same sampled labelled pairs.
            scores=[];per_event=[]
            for i in indices:
                pos,neg=sample_pairs(events[i].labels,evaluation.pairs_per_class,
                    stable_seed('cosine-auc-v1',pair_seed,events[i].event_id))
                def values(pairs):
                    return -np.linalg.norm(units[i][pairs[:,0]]-units[i][pairs[:,1]],axis=-1)
                positive,negative=values(pos),values(neg)
                scores.append((positive,negative))
                per_event.append({'run':events[i].event_id[0], 'luminosityBlock':events[i].event_id[1],
                    'event':events[i].event_id[2],'euclidean_roc_auc':roc_auc(positive,negative),
                    'auc_positive_pairs':len(pos),'auc_negative_pairs':len(neg)})
            positive,negative=(np.concatenate(part) for part in zip(*scores))
            rows[0]['euclidean_roc_auc']=roc_auc(positive,negative)
            write_csv(output/f'{split}_{kind}_native_auc_events.csv',per_event)
        metrics.extend(rows)
    return {'threshold': threshold, 'metrics': metrics}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    training = sub.add_parser('train')
    readout = sub.add_parser('readout')
    for q in (training, readout):
        q.add_argument('--data-dir', type=Path, required=True)
        q.add_argument('--output', type=Path, required=True)
        q.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
        q.add_argument('--cpu-threads', type=int, default=4)
        q.add_argument('--models', choices=['transformer', 'edgeconv'], nargs='+', default=['transformer'])
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--lc-cap', type=int, default=1028)
    training.add_argument('--embedding-dim', type=int, default=3)
    training.add_argument('--layers', type=int, default=3)
    training.add_argument('--geometry-bias', action='store_true')
    training.add_argument('--geometry-kind', choices=['none', 'xyz', 'angular', 'angular_z'], default='none')
    training.add_argument('--geometry-chunk-size', type=int, default=256)
    training.add_argument('--schedule', choices=['cosine', 'plateau'], default='cosine')
    training.add_argument('--warmup', type=float, default=.05)
    training.add_argument('--plateau-patience', type=int, default=8)
    training.add_argument('--plateau-factor', type=float, default=.5)
    training.add_argument('--plateau-min-delta', type=float, default=1e-4)
    training.add_argument('--plateau-min-lr', type=float, default=1e-6)
    training.add_argument('--plateau-max-reductions', type=int, default=3)
    training.add_argument('--train-seed', type=int, default=42)
    training.add_argument('--selection-seed', type=int, default=42)
    training.add_argument('--evaluation-seed', type=int, default=42)
    training.add_argument('--batch-size', type=int, default=8)
    training.add_argument('--microbatch-size', type=int)
    training.add_argument('--lr', type=float, default=3e-4)
    training.add_argument('--loss', choices=['supcon','discriminative','sphere_discriminative'], default='supcon')
    training.add_argument('--temperature', type=float, default=.1)
    training.add_argument('--delta-v', type=float, default=.5)
    training.add_argument('--delta-d', type=float, default=1.5)
    training.add_argument('--reg-weight', type=float, default=.001)
    training.add_argument('--energy-weighted', action='store_true')
    training.add_argument('--resume-from', type=Path, help='Completed-epoch checkpoint; same config/horizon; requires sibling best.pt and loss_curve.csv; NEW output')
    training.add_argument('--train-events', type=int, help='Smoke-only event limit; omitted reads full train')
    training.add_argument('--val-events', type=int, help='Smoke-only event limit; omitted reads full validation')
    training.add_argument('--reference-run', type=Path, help='Require identical raw train/val cohort to this manifest')
    training.add_argument('--diagnostic-events', type=int, default=0,
                          help='Stratified validation events to export at milestones and best; 0 disables')
    training.add_argument('--diagnostic-epochs', type=int, nargs='+', default=[20, 60, 100, 150])
    training.add_argument('--export-val-embeddings', action='store_true',
                          help='Cache all best-checkpoint validation raw embeddings during final evaluation')
    readout.add_argument('--source-run', type=Path, required=True)
    readout.add_argument('--events', type=int, default=1200)
    readout.add_argument('--evaluation-cap', type=int, help='Override inference LC cap on the same raw events; 0=all')
    readout.add_argument('--weights', choices=['unit', 'energy'], default='unit')
    readout.add_argument('--inference-batch-size', type=int)
    readout.add_argument('--raw-dc', type=float, nargs='+', default=[.25,.5,1.,2.])
    readout.add_argument('--euclidean-thresholds', type=float, nargs='+', default=[.01,.02,.05,.1,.2,.3,.45,.6,.8,1.,1.25,1.5,2.,2.5,3.,4.,6.])
    readout.add_argument('--latent-dc', type=float, nargs='+', default=[.1, .2, .3, .45])
    readout.add_argument('--physical-dc', type=float, nargs='+', default=[5., 10., 20., 40.])
    readout.add_argument('--rhoc', type=float, nargs='+', default=[2., 4., 8.])
    readout.add_argument('--outlier-factor', type=float, nargs='+', default=[2.])
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not args.data_dir.is_dir() or args.cpu_threads < 1 or len(set(args.models)) != len(args.models):
        p.error('Data directory, thread count or model list invalid')
    if args.action == 'train':
        if args.resume_from and (not args.resume_from.is_file() or len(args.models)!=1):
            p.error('Resume requires one model and an existing completed-epoch checkpoint')
        try:
            validate_objective(dict(name=args.loss,temperature=args.temperature,delta_v=args.delta_v,
                                   delta_d=args.delta_d,reg_weight=args.reg_weight,energy_weighted=args.energy_weighted))
        except ValueError as exc:p.error(str(exc))
        if args.geometry_bias and args.geometry_kind != 'none':
            p.error('Choose --geometry-bias or --geometry-kind, not both')
        if (args.geometry_bias or args.geometry_kind != 'none') and 'transformer' not in args.models:
            p.error('Geometry attention bias requires a Transformer')
        if not 0 <= args.warmup <= 1 or args.geometry_chunk_size < 1:
            p.error('Invalid warmup or geometry chunk size')
        if (args.plateau_patience < 1 or args.plateau_max_reductions < 1
                or not 0 < args.plateau_factor < 1 or not math.isfinite(args.plateau_min_delta)
                or args.plateau_min_delta < 0 or not 0 < args.plateau_min_lr <= args.lr):
            p.error('Invalid plateau policy')
        if any(getattr(args, key) < 1 for key in ('epochs', 'embedding_dim', 'layers', 'batch_size')):
            p.error('Epochs, dimensions, layers, batch size must be positive')
        if args.lc_cap < 0 or min(args.train_seed, args.selection_seed, args.evaluation_seed) < 0:
            p.error('Cap and seeds must be nonnegative')
        if args.diagnostic_events < 0 or any(v < 1 for v in args.diagnostic_epochs):
            p.error('Diagnostic count must be nonnegative and diagnostic epochs positive')
        if not math.isfinite(args.lr) or args.lr <= 0:
            p.error('LR must be finite and positive')
        if any(v is not None and v < 1 for v in (args.train_events, args.val_events, args.microbatch_size)):
            p.error('Event limits/microbatch must be positive')
    else:
        if args.evaluation_cap is not None and args.evaluation_cap < 0:
            p.error('Evaluation cap must be nonnegative')
        if args.events < 2 or any(not math.isfinite(v) or v <= 0 for values in
            (args.latent_dc, args.physical_dc, args.rhoc, args.outlier_factor, args.raw_dc, args.euclidean_thresholds) for v in values):
            p.error('Readout event count/grid invalid')
        if args.inference_batch_size is not None and args.inference_batch_size < 1:p.error('Invalid inference batch size')
    stopped = False
    def handler(*_):
        nonlocal stopped
        stopped = True
    def check_stop():
        if stopped:
            raise TrainingInterrupted
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    try:
        (train_experiment if args.action == 'train' else readout_experiment)(args, check_stop)
    except TrainingInterrupted:
        raise SystemExit(143) from None


if __name__ == '__main__':
    main()
