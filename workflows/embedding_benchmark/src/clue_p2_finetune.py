"""P2 CLUE-aware fine-tuning arms over the archived Transformer checkpoint.

Arms A0..A5 fine-tune the archived Transformer base from its frozen best.pt:
A0 continued SupCon control, A1 the sphere discriminative objective, and
A2..A5 SupCon plus CLUE-aware terms computed from a detached native-semantics
hard forest. Checkpoint selection uses calibration-half loss; validation
embeddings are then re-clustered with the frozen archived readout, a reduced
P1 retune on the calibration half and the archived average-linkage cutoff,
each scored on both validation halves. Test records are never opened.
"""
import argparse
import csv
import json
import multiprocessing
import os
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import perf_counter
import tracemalloc

import numpy as np
import scipy
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import clue_p1_tune as p1
from clue_diagnostics import analyse_event
from clue_losses import ARMS, LOSS_CLUE, LOSS_KERNEL, event_clue_terms
from clue_reference import (native_labels, partitions_equal, reference_clue)
from clue_comparison_runs import reference
from data import collate, epoch_order
from embedding_objectives import objective_components, objective_events
from evaluate import load_model
from io_utils import sha256, write_csv, write_json
from latent_diagnostics import clean_json
from metrics import build_linkage, cut_tree, normalize
from models import Encoder, ModelConfig, infonce
from next_experiments import infer_units, subset, validation_halves
from train import TrainConfig, TrainingRun, learning_rate_factor
from transformer_study import scan_frozen, update_boundaries

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CFG = dict(epochs=20, batch_size=8, microbatch_size=8, lr=1e-4,
                 weight_decay=.01, grad_clip=1., seed=42, bf16=False,
                 temperature=.1, checkpoint_every=100, milestone_every=0,
                 warmup=.05)
CHUNK = 1024
INFER_BATCH = 8
# compare bootstrap.csv keeps its four-statistic schema; p1.bootstrap_deltas may
# report additional statistics for stage-B releases.
COMPARE_BOOTSTRAP_STATS = ('mean_event_ari', 'matching_efficiency',
                           'matching_purity', 'f1')
READOUTS = ('frozen', 'retuned', 'average_linkage')
FROZEN_P2 = dict(space='unit', weight='E', kernel=LOSS_KERNEL,
                 params=dict(LOSS_CLUE))


class ClueFinetuneRun(TrainingRun):
    """TrainingRun with the arm loss; component means logged per epoch."""

    def __init__(self, *args, arm, forest_backend='torch', chunk=CHUNK,
                 **kw):
        self.arm = arm
        self.forest_backend = forest_backend
        self.chunk = chunk
        self.component_sums = {}
        super().__init__(*args, **kw)

    def _accumulate(self, name, value, count):
        phase = 'train' if self.model.training else 'validation'
        key = f'{phase}_{name}'
        self.component_sums[key] = (self.component_sums.get(key, 0.)
                                    + float(value.detach()) * count)

    def _objective_loss(self, batch, spec):
        features, labels, padding = collate(batch, self.device)
        energy = pad_sequence([torch.from_numpy(e.energy) for e in batch],
                              batch_first=True).to(self.device)
        with torch.autocast(device_type=self.device.type,
                            dtype=torch.bfloat16, enabled=self.config.bf16):
            z = self.model(features, padding)
        loss, parts = objective_components(z, labels, energy,
                                           spec['objective'])
        for name, value in parts.items():
            self._accumulate(name, value, len(batch))
        return loss

    def batch_loss(self, batch):
        spec = ARMS[self.arm]
        if 'objective' in spec:
            return self._objective_loss(batch, spec)
        features, labels, padding = collate(batch, self.device)
        with torch.autocast(device_type=self.device.type,
                            dtype=torch.bfloat16, enabled=self.config.bf16):
            z = self.model(features, padding)
        supcon = infonce(z, labels, temperature=self.config.temperature)
        self._accumulate('supcon', supcon, len(batch))
        total = supcon
        term_rows = {name: [] for name, _ in spec['terms']}
        for i, event in enumerate(batch):
            n = len(event.labels)
            y = labels[i, :n]
            known = y >= 0
            if not known.any():
                for name in term_rows:
                    term_rows[name].append(z[i, :1].sum() * 0.)
                continue
            zk = F.normalize(z[i, :n][known].float(), dim=-1)
            ek = torch.as_tensor(np.asarray(event.energy, dtype=np.float32),
                                 device=self.device)[known]
            values = event_clue_terms(zk, y[known], ek, term_rows.keys(),
                                      backend=self.forest_backend,
                                      chunk=self.chunk)
            for name in term_rows:
                term_rows[name].append(values[name])
        for name, weight in spec['terms']:
            value = torch.stack(term_rows[name]).mean()
            total = total + weight * value
            self._accumulate(name, value, len(batch))
        return total

    def train_epoch(self, epoch, order, events, validation, check_stop):
        self.component_sums = {}
        row = super().train_epoch(epoch, order, events, validation,
                                  check_stop)
        for key, value in self.component_sums.items():
            row[key] = (value / (len(events) if key.startswith('train_')
                                 else len(validation)))
        write_csv(self.output / 'loss_curve.csv', self.curves)
        return row


def reload_trained(path, digest, config, device):
    """Reload a P2 best.pt; archived train config is intentionally different."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['manifest_sha256'] != digest:
        raise ValueError('Checkpoint manifest fingerprint differs')
    if state['model_config'] != config['models']['transformer']:
        raise ValueError('Checkpoint model configuration differs')
    model = Encoder(ModelConfig(**state['model_config']))
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state


def version_block():
    return dict(torch=str(torch.__version__), numpy=np.__version__,
                scipy=scipy.__version__, python=sys.version.split()[0])


def event_row(readout, event, index, stat):
    """One reporting/calibration CSV row: ids, multiplicity and metrics."""
    run, lumi, number = event.event_id
    eff, pur = stat['matching_efficiency'], stat['matching_purity']
    return dict(readout=readout, event_index=index, run=run,
                luminosityBlock=lumi, event=number,
                truth_multiplicity=len(np.unique(
                    event.labels[event.labels >= 0])),
                ari=stat['ari'], matching_efficiency=eff,
                matching_purity=pur,
                f1=(2 * eff * pur / (eff + pur)
                    if eff is not None and pur is not None and eff + pur > 0
                    else None),
                matched_showers=stat['matched_showers'],
                truth_showers=stat['truth_showers'],
                reco_labelled=stat['reco_labelled'],
                reco_truth_ratio=stat['reco_truth_ratio'],
                rejected_lcs=stat['rejected_lcs'],
                rejected_energy=stat['rejected_energy'],
                rejected_energy_fraction=(
                    stat['rejected_energy'] / stat['total_energy']
                    if stat['total_energy'] else None))


def run_pilot(args, source, config, digest, events, tc, output, provenance,
              device):
    """One worst-size-batch update per arm (and backend); PILOT.json only."""
    (output / 'pilot').mkdir()
    train_events = events['train']
    hardest = sorted(train_events, key=lambda e: len(e.features),
                     reverse=True)[:tc.batch_size]
    base_path = source / 'transformer' / 'best.pt'
    boundaries = update_boundaries(train_events, tc, tc.epochs)
    planned = boundaries[-1]
    mc = ModelConfig(**config['models']['transformer'])
    records = []
    for arm in (args.arms or list(ARMS)):
        spec = ARMS[arm]
        batch = (objective_events(hardest, spec['objective'])
                 if 'objective' in spec else hardest)
        backends = (('reference', 'torch') if arm in ('A3', 'A4', 'A5')
                    else ('reference',))
        for backend in backends:
            torch.manual_seed(tc.seed)
            model, _ = load_model(base_path, 'transformer', digest, config,
                                  device)
            runner = ClueFinetuneRun(
                model, mc, tc, output / 'pilot' / f'{arm}_{backend}', digest,
                device, planned, arm=arm, forest_backend=backend)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            tracemalloc.start()
            t0 = perf_counter()
            loss = runner.update_batch(batch)
            seconds = perf_counter() - t0
            peak_traced = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            # Upper-bound projection: same worst-size batch x planned updates,
            # plus a no-grad loss pass scaled to 600 events x epochs.
            with torch.no_grad():
                t0 = perf_counter()
                runner.batch_loss(batch)
                val_seconds = perf_counter() - t0
            val_hours = (val_seconds / len(batch)) * 600 * tc.epochs / 3600
            records.append(dict(
                arm=arm, forest_backend=backend, loss=loss, seconds=seconds,
                lc_counts=[len(e.features) for e in batch],
                peak_traced_bytes=peak_traced,
                validation_seconds_per_batch=val_seconds,
                validation_hours_upper=val_hours,
                projected_train_hours_upper=(
                    seconds * planned / 3600 + val_hours),
                peak_cuda_allocated_bytes=(
                    torch.cuda.max_memory_allocated(device)
                    if device.type == 'cuda' else None),
                peak_cuda_reserved_bytes=(
                    torch.cuda.max_memory_reserved(device)
                    if device.type == 'cuda' else None)))
    write_json(output / 'PILOT.json', clean_json(dict(
        status='pilot_complete', batch_events=len(hardest),
        event_ids=[list(e.event_id) for e in hardest], updates=records,
        scope='one worst-size-batch update per arm; '
              'projected_train_hours_upper is an UPPER BOUND computed on the '
              'largest events - compare it against the arm walltime '
              '(A0/A1 06:00:00, A2-A5 12:00:00) before releasing the arm jobs')))
    provenance.update(status='pilot_complete', pilot_arms=[
        dict(arm=r['arm'], forest_backend=r['forest_backend'],
             seconds=r['seconds']) for r in records])
    write_json(output / 'RUN.json', clean_json(provenance))
    return 0


def score_readouts(args, output, model, events, calibration, reporting,
                   cutoff, min_cluster, methods):
    """Cache embeddings; score frozen/retuned/average-linkage on both halves."""
    t0 = perf_counter()
    raw = infer_units(model, events, INFER_BATCH, args.device_t, lambda: None,
                      normalized=False)
    emb_dir = output / 'validation_embeddings'
    emb_dir.mkdir()
    files = []
    for i, (event, z) in enumerate(zip(events, raw)):
        path = emb_dir / f'event_{i:05d}.npz'
        np.savez(path, raw=np.asarray(z, dtype=np.float32),
                 truth=event.labels, energy=event.energy,
                 event_id=np.asarray(event.event_id))
        files.append(dict(file=path.name, sha256=sha256(path),
                          event_id=[int(v) for v in event.event_id]))
    write_json(output / 'CACHE.json', clean_json(dict(files=files)))
    infer_seconds = perf_counter() - t0

    ev = [dict(truth=e.labels, energy=np.asarray(e.energy), raw=z)
          for e, z in zip(events, raw)]
    unit_pts = [np.ascontiguousarray(normalize(z), dtype=np.float32)
                for z in raw]
    wts = [np.asarray(e.energy, dtype=np.float64) for e in events]
    p1.reset_worker_events()
    p1.register_worker_events(
        ('unit', 'E'), [unit_pts[i] for i in calibration],
        [wts[i] for i in calibration])
    p1.register_worker_events(('score', 'unit', 'E'), unit_pts, wts)
    workers = max(1, args.workers if args.workers is not None
                  else int(os.environ.get('NCPUS', os.cpu_count() or 1)))
    pool = (multiprocessing.get_context('fork').Pool(workers)
            if workers > 1 else None)
    out = dict(readout_rows=[], event_rows={}, retune=None, workers=workers)
    try:
        bounds = p1.distance_bounds(ev, calibration, 'unit')
        median_w = float(np.median(np.concatenate(
            [wts[i] for i in calibration])))
        result = p1.search_readout(
            [unit_pts[i] for i in calibration],
            [wts[i] for i in calibration],
            [ev[i] for i in calibration],
            p1.sobol_trials(args.retune_trials, bounds, median_w, 'flat'),
            'flat', FROZEN_P2, p1.ARCHIVED_GRID, pool,
            space='unit', weight='E')
        methods |= result['methods']
        selected = result['selected']
        best = selected['best_ari'] or result['frozen_row']
        out['retune'] = dict(bounds=bounds, median_w=median_w,
                             rows=result['rows'],
                             selected=dict(job=dict(mode='p2-retune'),
                                           best_ari=selected['best_ari'],
                                           best_f1=selected['best_f1'],
                                           frozen=result['frozen_row'],
                                           candidates=len(result['candidates'])),
                             used_frozen_fallback=selected['best_ari'] is None)
        retuned_params = {k: best[k] for k in ('dc', 'rhoc', 'do', 'dm')}
        retuned_kernel = (best['kernel'],
                          tuple(json.loads(best['kernel_params'])))
        readouts = dict(
            frozen=dict(params=dict(LOSS_CLUE), kernel=LOSS_KERNEL),
            retuned=dict(params=retuned_params, kernel=retuned_kernel))
        for name, indices in (('calibration', calibration),
                              ('reporting', reporting)):
            for readout, spec in readouts.items():
                labels, used = p1.evaluate_labels(
                    indices, ('score', 'unit', 'E'), spec['params'],
                    spec['kernel'], pool)
                methods |= used
                stats = [p1.event_stat(labels[k], ev[i])
                         for k, i in enumerate(indices)]
                pooled = p1.pooled_metrics(stats)
                out['readout_rows'].append(dict(
                    readout=readout, half=name,
                    params=dict(spec['params']),
                    kernel=list(spec['kernel']), **pooled))
                out['event_rows'].setdefault(name, []).extend(
                    event_row(readout, events[i], i, stat)
                    for i, stat in zip(indices, stats))
            stats = [p1.event_stat(
                cut_tree(build_linkage(unit_pts[i]), len(ev[i]['truth']),
                         cutoff, min_cluster), ev[i])
                     for i in indices]
            out['readout_rows'].append(dict(
                readout='average_linkage', half=name, threshold=cutoff,
                min_cluster_size=min_cluster, **p1.pooled_metrics(stats)))
            out['event_rows'].setdefault(name, []).extend(
                event_row('average_linkage', events[i], i, stat)
                for i, stat in zip(indices, stats))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    out.update(infer_seconds=infer_seconds, ev=ev, unit_pts=unit_pts,
               wts=wts)
    return out


def frozen_diagnostics(args, output, ev, unit_pts, wts, reporting, methods):
    """analyse_event on reporting at the frozen setting, parity-exact only."""
    lcs, failed = [], []
    for i in reporting:
        res = reference_clue(unit_pts[i], wts[i], LOSS_CLUE['dc'],
                             LOSS_CLUE['rhoc'], LOSS_CLUE['do'],
                             LOSS_CLUE['dm'], kernel=LOSS_KERNEL)
        labels, how = native_labels(
            unit_pts[i], wts[i], LOSS_CLUE['dc'], LOSS_CLUE['rhoc'],
            LOSS_CLUE['do'], LOSS_CLUE['dm'], method=args.native,
            kernel=LOSS_KERNEL)
        methods.add(how)
        if not partitions_equal(res, labels)['equal']:
            failed.append(i)
            continue
        out = analyse_event(unit_pts[i], wts[i],
                            np.asarray(ev[i]['truth'], dtype=np.int64),
                            np.asarray(ev[i]['energy'], dtype=np.float64),
                            LOSS_CLUE['dc'], LOSS_CLUE['rhoc'],
                            LOSS_CLUE['do'], LOSS_CLUE['dm'], result=res)
        lcs.extend(out['lcs'])
    rows = p1.diag_category_rows(dict(frozen=lcs))
    if rows:
        write_csv(output / 'diag_category_totals.csv', rows)
    return failed


def run_train(args):
    started = perf_counter()
    source, config, manifest, digest = reference(args.source_run)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    device = torch.device(args.device)
    args.device_t = device
    torch.set_num_threads(args.cpu_threads)
    output = args.output
    if output.exists():
        raise FileExistsError('Choose a NEW output directory')
    output.mkdir(parents=True)
    events = scan_frozen(source, config, manifest, args.data_dir,
                         ('train', 'val'), lambda: None)
    calibration, reporting = validation_halves(events['val'])
    eval_summary = json.loads(
        (source / 'evaluation' / 'summary.json').read_text())
    cutoff = eval_summary['selected_thresholds']['transformer']
    min_cluster = config['evaluation']['min_cluster_size']
    base_path = source / 'transformer' / 'best.pt'
    tc = TrainConfig(**{**TRAIN_CFG, 'epochs': args.epochs})
    provenance = dict(
        schema=1, status='started', reference_run=str(source),
        reference_manifest_sha256=digest,
        reference_config_sha256=sha256(source / 'config.json'),
        base_checkpoint=str(base_path), base_checkpoint_sha256=sha256(base_path),
        command='clue-p2', pilot_only=bool(args.pilot_only),
        arm=args.arm, forest_backend=args.forest_backend,
        native_method=args.native, retune_trials=args.retune_trials,
        train=asdict(tc), device=args.device, cpu_threads=args.cpu_threads,
        sources={p.name: sha256(p)
                 for p in sorted((ROOT / 'src').glob('*.py'))},
        versions=version_block(), test_records_opened=False)
    write_json(output / 'RUN.json', clean_json(provenance))
    if args.pilot_only:
        return run_pilot(args, source, config, digest, events, tc, output,
                         provenance, device)

    spec = ARMS[args.arm]
    train_events = events['train']
    calib_in = subset(events['val'], calibration)
    if 'objective' in spec:
        train_events = objective_events(train_events, spec['objective'])
        calib_in = objective_events(calib_in, spec['objective'])
    boundaries = update_boundaries(train_events, tc, tc.epochs)
    planned, warmup_steps = boundaries[-1], boundaries[1]
    tc = replace(tc, warmup=warmup_steps / max(1, planned))
    provenance.update(arm=args.arm, arm_spec={k: v for k, v in spec.items()},
                      train=asdict(tc), planned_steps=planned,
                      warmup_steps=warmup_steps)
    torch.manual_seed(tc.seed)
    model, _ = load_model(base_path, 'transformer', digest, config, device)
    mc = ModelConfig(**config['models']['transformer'])
    runner = ClueFinetuneRun(model, mc, tc, output / 'transformer', digest,
                             device, planned, arm=args.arm,
                             forest_backend=args.forest_backend)
    runner.scheduler = torch.optim.lr_scheduler.LambdaLR(
        runner.optimizer,
        lambda i: learning_rate_factor(i, planned, warmup_steps))
    base_loss = runner.validate(calib_in, lambda: None)
    provenance['base_calibration_loss'] = base_loss
    write_json(output / 'RUN.json', clean_json(provenance))
    for epoch in range(1, tc.epochs + 1):
        runner.train_epoch(epoch,
                           epoch_order(len(train_events), tc.seed, epoch),
                           train_events, calib_in, lambda: None)
    best, _ = reload_trained(output / 'transformer' / 'best.pt', digest,
                             config, device)
    provenance['checkpoint_sha256'] = sha256(
        output / 'transformer' / 'best.pt')

    p1._WORKER_METHOD = args.native
    methods = set()
    scored = score_readouts(args, output, best, events['val'], calibration,
                            reporting, cutoff, min_cluster, methods)
    write_csv(output / 'retune_trials.csv', scored['retune']['rows'])
    write_json(output / 'retune_selected.json',
               clean_json(scored['retune']['selected']))
    write_json(output / 'readout_summary.json', clean_json(
        dict(readouts=scored['readout_rows'], bounds=scored['retune']['bounds'],
             median_w=scored['retune']['median_w'],
             retune_trials=args.retune_trials,
             retune_used_frozen_fallback=scored['retune']['used_frozen_fallback'])))
    write_csv(output / 'calibration_events.csv',
              scored['event_rows']['calibration'])
    write_csv(output / 'reporting_events.csv',
              scored['event_rows']['reporting'])
    failed = frozen_diagnostics(args, output, scored['ev'],
                                scored['unit_pts'], scored['wts'],
                                reporting, methods)
    provenance['status'] = 'complete'
    write_json(output / 'RUN.json', clean_json(provenance))
    write_json(output / 'SUMMARY.json', clean_json(dict(
        status='ok', stage='p2-train', arm=args.arm,
        arm_spec={k: v for k, v in spec.items()},
        native_method=sorted(methods), workers=scored['workers'],
        calibration_events=len(calibration),
        reporting_events=len(reporting),
        reporting_events_scored=True, test_records_opened=False,
        diag_parity_failed=failed,
        infer_seconds=scored['infer_seconds'],
        elapsed=runner.elapsed, versions=version_block(), argv=sys.argv,
        total_seconds=perf_counter() - started)))
    return 0


def read_event_stats(path):
    """per-readout per-event stat dicts keyed by event id."""
    stats = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = (int(row['run']), int(row['luminosityBlock']),
                   int(row['event']))
            stats.setdefault(row['readout'], {})[key] = dict(
                ari=float(row['ari']) if row['ari'] else None,
                matched_showers=float(row['matched_showers']),
                truth_showers=float(row['truth_showers']),
                reco_labelled=float(row['reco_labelled']))
    return stats


def run_compare(args):
    started = perf_counter()
    output = args.output
    if output.exists():
        raise FileExistsError('Choose a NEW output directory')
    output.mkdir(parents=True)
    arms = {}
    for directory in args.arms:
        directory = Path(directory)
        summary = json.loads((directory / 'SUMMARY.json').read_text())
        arms[summary['arm']] = directory
    if 'A0' not in arms:
        raise ValueError('compare needs the A0 arm output among --arms')
    base_events = read_event_stats(arms['A0'] / 'reporting_events.csv')
    base_diag = {}
    diag_path = arms['A0'] / 'diag_category_totals.csv'
    if diag_path.is_file():
        with diag_path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                base_diag[row['category']] = float(row['energy_fraction'])
    comparison_rows, boot_rows, shift_rows = [], [], []
    for arm, directory in sorted(arms.items()):
        if arm == 'A0':
            continue
        arm_events = read_event_stats(directory / 'reporting_events.csv')
        for readout in ('frozen', 'retuned'):
            arm_stats = arm_events.get(readout, {})
            base_stats = base_events.get(readout, {})
            if set(arm_stats) != set(base_stats):
                raise ValueError(
                    f'{arm} {readout}: reporting event-id sets differ from A0')
            keys = sorted(arm_stats)
            s_arm = [arm_stats[k] for k in keys]
            s_base = [base_stats[k] for k in keys]
            pooled_arm = p1.pooled_metrics([
                dict(s, matching_efficiency=None, matching_purity=None,
                     reco_truth_ratio=None, rejected_lcs=0, rejected_energy=0.,
                     total_energy=0.) for s in s_arm])
            pooled_base = p1.pooled_metrics([
                dict(s, matching_efficiency=None, matching_purity=None,
                     reco_truth_ratio=None, rejected_lcs=0, rejected_energy=0.,
                     total_energy=0.) for s in s_base])
            comparison_rows.append(dict(
                arm=arm, readout=readout, events=len(keys),
                arm_mean_event_ari=pooled_arm['mean_event_ari'],
                a0_mean_event_ari=pooled_base['mean_event_ari'],
                delta_mean_event_ari=(
                    pooled_arm['mean_event_ari']
                    - pooled_base['mean_event_ari']
                    if pooled_arm['mean_event_ari'] is not None
                    and pooled_base['mean_event_ari'] is not None else None),
                arm_matching_efficiency=pooled_arm['matching_efficiency'],
                a0_matching_efficiency=pooled_base['matching_efficiency'],
                arm_matching_purity=pooled_arm['matching_purity'],
                a0_matching_purity=pooled_base['matching_purity']))
            for row in p1.bootstrap_deltas(s_arm, s_base):
                if row['statistic'] in COMPARE_BOOTSTRAP_STATS:
                    boot_rows.append(dict(arm=arm, readout=readout, **row))
        diag_path = directory / 'diag_category_totals.csv'
        arm_diag = {}
        if diag_path.is_file():
            with diag_path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    arm_diag[row['category']] = float(row['energy_fraction'])
        for category in sorted(set(arm_diag) | set(base_diag)):
            a, b = arm_diag.get(category), base_diag.get(category)
            shift_rows.append(dict(
                arm=arm, category=category, arm_fraction=a, a0_fraction=b,
                shift=a - b if a is not None and b is not None else None))
    write_csv(output / 'comparison.csv', comparison_rows)
    write_csv(output / 'bootstrap.csv', boot_rows)
    write_csv(output / 'category_shift.csv', shift_rows)
    write_json(output / 'SUMMARY.json', clean_json(dict(
        status='ok', stage='p2-compare',
        arms={arm: str(d) for arm, d in sorted(arms.items())},
        comparisons=len(comparison_rows), argv=sys.argv,
        versions=version_block(), test_records_opened=False,
        total_seconds=perf_counter() - started)))
    return 0


def run(args):
    if args.mode == 'train':
        if not args.pilot_only and args.arm is None:
            raise ValueError('--arm is required for train mode')
        if args.source_run is None or args.data_dir is None:
            raise ValueError('--source-run and --data-dir are required')
        return run_train(args)
    if args.mode == 'compare':
        if not args.arms:
            raise ValueError('--arms is required for compare mode')
        return run_compare(args)
    raise ValueError(f'Unknown mode {args.mode!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'compare'], required=True)
    parser.add_argument('--arm', choices=sorted(ARMS), default=None,
                        help='Training arm (required unless --pilot-only)')
    parser.add_argument('--arms', nargs='*', default=None,
                        help='Pilot arm list, or compare output directories')
    parser.add_argument('--pilot-only', action='store_true',
                        help='One update_batch per arm on the largest events')
    parser.add_argument('--source-run', type=Path, default=None,
                        help='Archived reference run (config/manifest/model)')
    parser.add_argument('--data-dir', type=Path, default=None,
                        help='Dataset directory (train/val partitions only)')
    parser.add_argument('--output', type=Path, required=True,
                        help='NEW output directory (must not exist)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--forest-backend', choices=['reference', 'torch'],
                        default='torch')
    parser.add_argument('--native', choices=['auto', 'wrapper', 'direct'],
                        default='auto', help='Native binding path (recorded)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Event-parallel workers (default $NCPUS or cpu count)')
    parser.add_argument('--retune-trials', type=int, default=64,
                        help='Sobol trials for the calibration readout retune')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Training epochs (fixture tests shorten this)')
    parser.add_argument('--cpu-threads', type=int, default=4)
    args = parser.parse_args()
    if args.retune_trials < 1:
        parser.error('--retune-trials must be positive')
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    sys.exit(run(args))


if __name__ == '__main__':
    main()
