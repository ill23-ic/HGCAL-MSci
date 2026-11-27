#!/usr/bin/env python3
"""Preview/reverse conservative RCS home organisation; never relocate environments."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import socket
import subprocess


def write(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def identify(path):
    """Classify only recognisable UROP names from the supplied listing."""
    name, lower = path.name, path.name.lower()
    if name == 'CLUEEEE.tgz':
        return 'hgcal', 'archives'
    if (lower.startswith(('a100_run', 'tp15_', 'tp25_', 'tp35_', 'tp45_'))
            or 'pidonet' in lower):
        topic = 'pidonet'
    elif (lower.startswith(('rf_', 'run_rf', 'paper_matched', 'analyse_'))
          or name in {'angular_analysis_outputs', 'fine_sweep1.py', 'fine_sweep2.py',
                      'analyse_boundary_trajectories.py', 'inspect_rf_sot_results.sh',
                      'make_all_highres_videos.sh', 'make_final_rf_sot_pbs.py',
                      'submit_RF_pipeline.sh', 'run_bias_field_sweep.pbs',
                      'run_boundary_videos_15ns.pbs', 'run_boundary_videos_15ns_test.pbs',
                      'run_epsilon_sweep.pbs', 'run_sweep_vid.pbs', 'trajectory_analysis.log',
                      'fft_data_diagnostic_summary.csv'}
          or lower.startswith(('final_angle', 'final_angular', 'all_rf_', 'arnold_tongues'))):
        topic = 'rf_sot'
    elif (lower.startswith(('hysteresis', 'hysterisis', 'nanomagnet', 'mumaxfmr',
                            'mumax_env_backup'))
          or name in {'excitation.ipynb', 'resonance.ipynb', 'sweep.ipynb'}):
        topic = 'mumax'
    else:
        return None
    if lower.endswith(('.tar.gz', '.tgz', '.zip')):
        category = 'archives'
    elif path.is_dir():
        category = 'analysis' if 'analys' in lower else 'runs'
    elif lower.endswith('.ipynb'):
        category = 'notebooks'
    elif lower.endswith(('.pbs', '.sh')):
        category = 'jobs'
    elif lower.endswith(('.py', '.mx3')):
        category = 'code'
    elif lower.endswith('.log') or re.search(r'\.[oe]\d+$', lower):
        category = 'logs'
    elif lower.endswith(('.csv', '.npz')):
        category = 'tables_data'
    elif lower.endswith(('.png', '.pdf', '.svg')):
        category = 'figures'
    elif lower.endswith(('.yml', '.yaml')):
        category = 'config'
    elif lower.endswith('.txt'):
        category = 'reports'
    else:
        return None
    return topic, category


def identity(path):
    stat = path.lstat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def idle():
    result = subprocess.run(['qstat', '-u', getpass.getuser()], capture_output=True, text=True)
    if result.returncode or result.stdout.strip():
        raise RuntimeError('qstat is not empty or failed. Inspect jobs before moving files:\n'
                           + result.stdout + result.stderr)


def plan(home):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    items, review = [], []
    for source in sorted(home.iterdir()):
        if source.name.startswith('.') or source.is_symlink():
            continue
        classification = identify(source)
        if classification is None:
            if source.name.lower().startswith('untitled') or source.name == 'requirements.txt':
                review.append(source.name)
            continue
        topic, category = classification
        date = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc)
        base = home / 'HGCAL/archives' if topic == 'hgcal' else (
            home / 'UROP/organized' / topic / date.strftime('%Y-%m') / category)
        target = base / source.name
        items.append({'source': str(source), 'target': str(target),
                      'identity': identity(source), 'mtime_utc': date.isoformat(),
                      'topic': topic, 'category': category})
    record = {'home': str(home), 'host': socket.gethostname(), 'state': 'planned',
              'date_basis': 'UTC modification date of the top-level entry; not experiment date',
              'compatibility_links': True, 'moves': items, 'needs_review': review}
    directory = home / 'UROP/organisation'
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f'plan_{stamp}.json'
    write(output, record)
    for item in items:
        print(f'{Path(item["source"]).name} -> {Path(item["target"]).relative_to(home)}')
    print('\nCounts:', dict(Counter(item['topic'] for item in items)))
    print('Left for review:', ', '.join(review) or '(none)')
    print('No work files moved. Plan:', output)
    return output


def load(path):
    record = json.loads(path.read_text())
    home = Path(record['home']).resolve()
    if not path.resolve().is_relative_to(home / 'UROP/organisation'):
        raise ValueError('Plan must be stored under HOME/UROP/organisation')
    for item in record['moves']:
        source, target = Path(item['source']), Path(item['target'])
        if (source.parent != home or source.name.startswith('.') or
                source.name in {'UROP', 'HGCAL', 'miniforge3'}):
            raise ValueError('Only nonhidden top-level home entries may be moved')
        resolved = target.resolve()
        if not (resolved.is_relative_to(home / 'UROP/organized') or
                (source.name == 'CLUEEEE.tgz' and resolved == home / 'HGCAL/archives/CLUEEEE.tgz')):
            raise ValueError('Destination outside approved organisation folders')
        if target.name != source.name:
            raise ValueError('Original names must be preserved')
    return record


def apply(path):
    record = load(path)
    if record['state'] != 'planned':
        raise ValueError('Plan already used; inspect it or undo before replanning')
    idle()
    # Validate every move before starting. Do not overwrite destinations.
    for item in record['moves']:
        source, target = Path(item['source']), Path(item['target'])
        if source.is_symlink() or identity(source) != item['identity']:
            raise ValueError(f'Source changed since planning: {source}')
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    record['state'] = 'applying'
    write(path, record)
    try:
        for item in record['moves']:
            source, target = Path(item['source']), Path(item['target'])
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.stat().st_dev != target.parent.stat().st_dev:
                raise ValueError('Refusing cross-filesystem copying: ' + str(source))
            source.rename(target)
            # Keep old absolute paths available to existing scripts/notebooks.
            source.symlink_to(os.path.relpath(target, source.parent), target_is_directory=target.is_dir())
            item['done'] = True
            write(path, record)
    except BaseException:
        record['state'] = 'partial; use undo'
        write(path, record)
        raise
    record['state'] = 'applied'
    write(path, record)
    print(f'Grouped {len(record["moves"])} entries. Old paths retained as symlinks.')
    print('Undo with: python3 rcs_organise.py undo', path)


def undo(path):
    record = load(path)
    idle()
    restore = []
    for item in reversed(record['moves']):
        source, target = Path(item['source']), Path(item['target'])
        if not target.exists():
            if source.exists() and not source.is_symlink() and identity(source)[:2] == item['identity'][:2]:
                continue  # This entry was never moved, or has already been restored.
            raise ValueError('Cannot locate original entry: ' + str(source))
        if identity(target)[:2] != item['identity'][:2]:
            raise ValueError('Destination identity changed: ' + str(target))
        if source.is_symlink():
            if source.resolve() != target.resolve():
                raise ValueError('Compatibility link changed: ' + str(source))
        elif source.exists():
            raise FileExistsError(source)
        restore.append((source, target))
    for source, target in restore:
        if source.is_symlink():
            source.unlink()  # Remove only the checked compatibility link.
        target.rename(source)
    record['state'] = 'undone'
    write(path, record)
    print('Original paths restored. Empty organisation directories retained for audit.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    preview = sub.add_parser('plan', help='Save a preview; do not move work files')
    preview.add_argument('--home', type=Path, default=Path.home())
    for name in ('apply', 'undo'):
        command = sub.add_parser(name)
        command.add_argument('manifest', type=Path)
    args = parser.parse_args()
    if args.action == 'plan':
        plan(args.home.expanduser().resolve())
    else:
        path = args.manifest.expanduser().resolve()
        load(path)  # Validate before creating the operation lock.
        with (path.parent / '.organisation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (apply if args.action == 'apply' else undo)(path)


if __name__ == '__main__':
    main()
