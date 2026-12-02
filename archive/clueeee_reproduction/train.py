#!/usr/bin/env python3
"""Terminal wrapper for the unchanged, locally supplied CLUEEEE baseline."""
import argparse
import contextlib
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_splits(data_dir, manifest):
    """Use the exact supplied file split; reject duplicates and path escapes."""
    saved = json.loads(manifest.read_text())
    if set(saved) != {'train', 'val', 'test'}:
        raise ValueError('Split manifest must contain train, val and test')
    seen, splits = set(), {}
    for split, names in saved.items():
        if not isinstance(names, list) or not names:
            raise ValueError(f'Empty or invalid {split} split')
        splits[split] = []
        for name in names:
            if not isinstance(name, str):
                raise ValueError('Split paths must be strings')
            relative = Path(name)
            path = (data_dir / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(data_dir):
                raise ValueError(f'Split path escapes data directory: {name}')
            if not name.endswith('.jsonl.gz') or not path.is_file():
                raise FileNotFoundError(path)
            if path in seen:
                raise ValueError(f'Duplicate file across splits: {name}')
            seen.add(path)
            splits[split].append(path)
    return saved, splits


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def execute(args, run_dir):
    # Imports are delayed so --help and manifest checks need no ML environment.
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Request a GPU and use CUDA-enabled PyTorch. '
                           'CPU verification requires explicit --device cpu.')
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    os.environ.setdefault('MPLCONFIGDIR', str(run_dir / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import sklearn

    sys.path.insert(0, str(args.code_dir))
    import ticl_gnn as g

    config = json.loads(args.config.read_text())
    config['epochs'] = args.epochs or (2 if args.mode == 'smoke' else 5)
    config['max_train_events'] = config['max_eval_events'] = None
    if args.mode == 'smoke':
        config['max_nodes'] = 64
    cfg = g.TrainConfig(**config)
    saved_splits, splits = read_splits(args.data_dir, args.splits)
    write_json(run_dir / 'config.json', asdict(cfg))
    write_json(run_dir / 'splits.json', saved_splits)

    def groups(paths):
        result = {}
        for path in paths:
            result.setdefault(path.parent.parent.name, []).append(path)
        return result

    # Test data is checked for manifest existence only, never cached or evaluated.
    sources = {key: splits[key] for key in ('train', 'val')}
    if args.mode == 'smoke':
        sources = {key: [paths[0] for _, paths in sorted(groups(value).items())]
                   for key, value in sources.items()}
    write_json(run_dir / 'used_files.json', {
        key: [str(path.relative_to(args.data_dir)) for path in paths]
        for key, paths in sources.items()})
    metadata = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'mode': args.mode, 'device': str(device), 'python': sys.version,
        'platform': platform.platform(), 'torch': torch.__version__,
        'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
        'scikit_learn': sklearn.__version__, 'torch_cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'pbs_job_id': os.environ.get('PBS_JOBID'),
        'data_dir': str(args.data_dir), 'cache_dir': str(args.cache_dir),
        'code_dir': str(args.code_dir), 'threads': args.threads,
        'source_sha256': {name: sha256(args.code_dir / name)
                          for name in ('ticl_gnn.py', 'ticl_soft_clue.py')},
        'runner_sha256': sha256(Path(__file__)),
        'input_config_sha256': sha256(args.config),
        'split_manifest_sha256': sha256(args.splits),
        'smoke_event_limits_per_sample': {'train': 2, 'val': 1}
        if args.mode == 'smoke' else None,
        'scheduler_note': f'Unchanged fit(): cosine T_max={cfg.epochs}; '
                          'a shortened trial is not a prefix of the 15-epoch LR schedule.',
        'test_evaluated': False,
    }
    write_json(run_dir / 'environment.json', metadata)
    print(f'Run: {run_dir}\nDevice: {device}; PyTorch {torch.__version__}', flush=True)
    print(json.dumps(asdict(cfg), indent=2), flush=True)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    # The original cache writer uses shared temporary names: serialize preparation.
    with (args.cache_dir / '.prepare.lock').open('a') as lock:
        print('Waiting for exclusive cache preparation lock...', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = g.prepare_cache(sources, args.data_dir, args.cache_dir)

    class SmokeDataset(g.EventDataset):
        """Balanced tiny subset; a global cap would only exercise the first sample."""
        def __iter__(self):
            for _, paths in sorted(groups(self.files).items()):
                subset = g.EventDataset(paths, self.cfg, training=self.training,
                                        max_events=2 if self.training else 1)
                subset.set_epoch(self.epoch)
                yield from subset

    dataset = SmokeDataset if args.mode == 'smoke' else g.EventDataset
    train_data = dataset(cached['train'], cfg, training=True)
    val_data = dataset(cached['val'], cfg)
    train_loader, val_loader = map(g.make_loader, (train_data, val_data))
    counts = {}
    for key, paths in cached.items():
        counts[key] = {}
        for sample, files in sorted(groups(paths).items()):
            count = 0
            for path in files:
                with np.load(path, allow_pickle=False) as saved:
                    count += int((np.diff(saved['offsets']) >= 2).sum())
            counts[key][sample] = min(count, 2 if key == 'train' else 1) \
                if args.mode == 'smoke' else count
    write_json(run_dir / 'event_counts.json', counts)
    print('Events:', json.dumps(counts), flush=True)

    # Real-event checks across all multiplicities, without optimizer updates.
    g.seed_everything(cfg.seed)
    probe = g.TICLGraphTransformer(cfg).to(device)
    checks = []
    for sample, paths in sorted(groups(cached['val']).items()):
        raw = next(iter(g.EventDataset(paths[:1], cfg, max_events=1)))
        event = g.to_device(raw, device)
        probe.train()
        probe.zero_grad(set_to_none=True)
        loss, parts, _, clusters = g.objective(probe, event, cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite probe loss: {sample}')
        torch.testing.assert_close(clusters.memberships.sum(-1) + clusters.noise,
                                   torch.ones(len(event['labels']), device=device),
                                   atol=1e-4, rtol=1e-4)
        loss.backward()
        gradients = [p.grad for p in probe.parameters() if p.grad is not None]
        norm = sum(float(grad.square().sum()) for grad in gradients) ** .5
        if not all(torch.isfinite(grad).all() for grad in gradients) or not norm > 0:
            raise FloatingPointError(f'Invalid probe gradient: {sample}')
        checks.append({'sample': sample, 'key': raw['key'], 'gradient_norm': norm,
                       'loss': float(loss.detach())})
    write_json(run_dir / 'preflight.json', checks)
    del probe
    # Reset RNG after diagnostics: diagnostics do not affect training initialization.
    g.seed_everything(cfg.seed)
    model = g.TICLGraphTransformer(cfg).to(device)
    history = g.fit(model, train_loader, val_loader, cfg, device, run_dir)
    checkpoint = torch.load(run_dir / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    best = next(row for row in history if row['epoch'] == checkpoint['epoch'])
    write_json(run_dir / 'validation_metrics.json', best['val'])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for split, style in [('train', '-'), ('val', '--')]:
        axes[0].plot([r['epoch'] for r in history], [r[split]['loss'] for r in history],
                     style, label=split)
        for name in ('contrastive', 'clue'):
            axes[1].plot([r['epoch'] for r in history], [r[split][name] for r in history],
                         style, label=f'{split} {name}')
    for name in ('ari', 'pair_f1', 'noise_fraction'):
        axes[2].plot([r['epoch'] for r in history], [r['val'][name] for r in history], label=name)
    for ax, title in zip(axes, ('Joint loss', 'Loss components', 'Validation clustering')):
        ax.set(xlabel='Epoch', title=title)
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(run_dir / 'training_curves.png', dpi=150)
    plt.close(fig)

    samples = sorted(groups(cached['val']).items())
    fig, axes = plt.subplots(len(samples), 2, figsize=(11, 4 * len(samples)), squeeze=False)
    examples = []
    with torch.no_grad():
        for row, (sample, paths) in enumerate(samples):
            raw = next(iter(g.EventDataset(paths[:1], cfg, max_events=1)))
            event = g.to_device(raw, device)
            z = model(event['features'], event['graph_xyz'])
            soft = model.clue(z, event['weights'], tags=event['indices'])
            prediction = soft.hard_labels()
            xyz, truth, pred = raw['xyz'].numpy(), raw['labels'].numpy(), prediction.cpu().numpy()
            example = {'sample': sample, 'key': raw['key'], 'event_id': raw['event_id'],
                       'sampled_nodes': len(truth), 'original_nodes': raw['original_nodes'],
                       **g.hard_metrics(event['labels'], prediction)}
            examples.append(example)
            np.savez_compressed(run_dir / f'example_{sample}.npz', event_key=raw['key'],
                event_id=np.asarray(raw['event_id'], dtype=np.uint64),
                original_nodes=raw['original_nodes'], cluster_indices=raw['indices'].numpy(),
                xyz=xyz, E=raw['energy'].numpy(), gen_idx=truth,
                embeddings=z.cpu().numpy(), predicted_labels=pred,
                memberships=soft.memberships.cpu().numpy(), noise=soft.noise.cpu().numpy())
            for ax, labels, title in zip(axes[row], (truth, pred), ('Truth', 'Prediction')):
                known = labels >= 0
                _, colors = np.unique(labels[known], return_inverse=True)
                ax.scatter(xyz[known, 0], xyz[known, 1], c=colors, cmap='tab20', s=8)
                ax.scatter(xyz[~known, 0], xyz[~known, 1], color='grey', marker='x', s=12)
                ax.set(xlabel='x [cm]', ylabel='y [cm]',
                       title=f'{sample}: {title}; {len(np.unique(labels[known]))} groups')
            axes[row, 0].text(.02, .02, f'{len(truth)}/{raw["original_nodes"]} nodes',
                                   transform=axes[row, 0].transAxes)
    fig.suptitle('Validation examples; group colours are local to each panel')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(run_dir / 'validation_examples.png', dpi=120)
    plt.close(fig)
    write_json(run_dir / 'examples.json', examples)
    lines = ['# Preliminary CLUEEEE baseline', '',
             f'Mode: **{args.mode}**. Device: **{device}**. '
             f'Completed epochs: **{len(history)}**. Best validation epoch: **{best["epoch"]}**.', '',
             '| Validation metric | Value |', '|---|---:|']
    lines += [f'| {key} | {value:.6g} |' for key, value in best['val'].items()]
    lines += ['', 'These are event-average metrics on sampled validation nodes. '
              'The test split was not evaluated. Smoke results are a technical check only.', '',
              'The architecture and supplied provided-mode joint objective are unchanged. '
              f'The existing cosine scheduler uses T_max={cfg.epochs}; a short trial is not '
              'an exact prefix of the original 15-epoch learning-rate schedule.', '',
              'See training_curves.png, validation_examples.png, environment.json, '
              'event_counts.json, preflight.json and examples.json for provenance.', '']
    (run_dir / 'RESULTS.md').write_text('\n'.join(lines))
    print(f'Best epoch: {best["epoch"]}\n{json.dumps(best["val"], indent=2)}', flush=True)
    print('Complete. Test split untouched. Results:', run_dir, flush=True)
    return {'state': 'complete', 'completed_epochs': len(history), 'best_epoch': best['epoch'],
            'checkpoint_reload': 'passed', 'test_evaluated': False,
            'finished_utc': datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'trial'), default='trial')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--epochs', type=int, help='Default: smoke 2, trial 5')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent / 'CLUEEEE/closeby_layer_clusters')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'local/cache')
    parser.add_argument('--code-dir', type=Path, default=ROOT / 'local/working')
    parser.add_argument('--config', type=Path, default=ROOT / 'local/original/config.json')
    parser.add_argument('--splits', type=Path, default=ROOT / 'local/original/splits.json')
    parser.add_argument('--run-dir', type=Path, help='Must not already exist')
    args = parser.parse_args()
    if args.threads < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error('threads and epochs must be positive')
    for name in ('data_dir', 'cache_dir', 'code_dir', 'config', 'splits'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    read_splits(args.data_dir, args.splits)
    for path in (args.config, args.code_dir / 'ticl_gnn.py', args.code_dir / 'ticl_soft_clue.py'):
        if not path.is_file():
            parser.error(f'Missing required input: {path}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir = (args.run_dir or ROOT / 'local/runs' / f'{args.mode}_{stamp}').expanduser().resolve()
    if run_dir.is_relative_to(args.data_dir) or args.cache_dir.is_relative_to(args.data_dir):
        parser.error('Outputs and cache must be outside the source data directory')
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / 'run.log').open('w', buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            write_json(run_dir / 'status.json', {'state': 'running'})
            try:
                status = execute(args, run_dir)
            except BaseException as error:
                write_json(run_dir / 'status.json', {'state': 'failed', 'error': str(error)})
                traceback.print_exc()
                raise SystemExit(1)
            write_json(run_dir / 'status.json', status)


if __name__ == '__main__':
    main()
