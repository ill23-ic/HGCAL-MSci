"""Post-training geometry, fragmentation and separate encoder/readout timings.

Uses only saved best.pt weights, saved validation cutoffs and manifest-selected
LCs. Never tunes a cutoff or trains. Outputs go to a new directory. Runtime
imports are deferred so geometry calculations can also be used independently.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist


def wrap_phi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def eta_phi(xyz):
    """Observed LC directions about the detector origin, not latent coordinates."""
    xyz = np.asarray(xyz, dtype=float)
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    eta = np.divide(xyz[:, 2], rho, out=np.full(len(xyz), np.nan), where=rho > 0)
    return np.column_stack((np.arcsinh(eta), np.arctan2(xyz[:, 1], xyz[:, 0])))


def distances(left, right, space):
    if space == 'eta_phi':
        deta = left[:, None, 0] - right[None, :, 0]
        dphi = wrap_phi(left[:, None, 1] - right[None, :, 1])
        return np.hypot(deta, dphi)
    return cdist(left, right, metric='euclidean')


def cluster_geometry(points, labels, energy, *, space='latent_unit', weighting='energy'):
    """Energy-weighted (or uniform) geometry within one event/partition.

    Centroids of unit embeddings are arithmetic means, NOT re-normalized.
    Within-cluster pair RMS is exact for Euclidean coordinates and weights:
    sqrt(2 * S**2 * variance / (S**2 - sum(w**2))), excluding self pairs.
    Eta/phi uses mean eta and circular mean phi with wrapped delta-R distances.
    Cluster rows are averaged equally for the event summary; events are not
    pooled by LC count. Invalid/zero-weight clusters and coincident centres are
    reported explicitly instead of being turned into artificial zero ratios.
    """
    points, labels, energy = np.asarray(points, float), np.asarray(labels), np.asarray(energy, float)
    if points.ndim != 2 or len(points) != len(labels) or energy.shape != labels.shape:
        raise ValueError('Expected points (N,D), labels (N,), energy (N,)')
    if weighting not in ('energy', 'uniform'):
        raise ValueError('weighting must be energy or uniform')
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError('Energy must be finite and nonnegative')
    weights = energy if weighting == 'energy' else np.ones(len(energy))
    records, centers = [], []
    finite_points = np.isfinite(points).all(axis=1)
    for group in np.unique(labels[labels >= 0]):
        member = labels == group
        keep = member & finite_points
        x, w = points[keep], weights[keep]
        total = w.sum()
        center = np.full(points.shape[1], np.nan)
        radius = rms = pair_rms = np.nan
        if len(x) and total > 0:
            center = np.sum(w[:, None] * x, axis=0) / total
            if space == 'eta_phi':
                vector = np.sum(w * np.exp(1j * x[:, 1]))
                center[1] = np.angle(vector) if abs(vector) > 1e-12 * total else np.nan
            if np.isfinite(center).all():
                d = distances(x, center[None, :], space).ravel()
                radius, rms = float(w @ d / total), float(np.sqrt(w @ (d*d) / total))
                denominator = total**2 - w @ w
                if space != 'eta_phi' and denominator > 1e-12 * total**2:
                    pair_rms = float(np.sqrt(2 * total**2 * rms**2 / denominator))
        centers.append(center)
        records.append(dict(cluster=int(group), n_lcs=int(member.sum()),
                            geometry_lcs=int(keep.sum()), energy=float(energy[member].sum()),
                            valid_center=bool(np.isfinite(center).all()),
                            radius_mean=radius, radius_rms=rms, within_pair_rms=pair_rms,
                            nearest_center=np.nan, radius_over_nearest=np.nan,
                            coincident_center=False))
    valid = np.array([i for i, r in enumerate(records) if r['valid_center']], dtype=int)
    pair_sum, pair_count = 0.0, 0
    if len(valid) >= 2:
        centers = np.asarray(centers)[valid]
        for start in range(0, len(valid), 128):
            distance = distances(centers[start:start+128], centers, space)
            row_ix = np.arange(len(distance))
            distance[row_ix, start + row_ix] = np.inf
            nearest = distance.min(axis=1)
            finite = distance[np.isfinite(distance)]
            pair_sum += finite.sum()
            pair_count += len(finite)  # Ordered pairs give the same mean as unordered pairs.
            for offset, sep in enumerate(nearest):
                r = records[valid[start+offset]]
                r['nearest_center'] = float(sep)
                r['coincident_center'] = bool(sep <= 1e-12)
                if sep > 1e-12:
                    r['radius_over_nearest'] = r['radius_mean'] / float(sep)

    def average(key, subset=None):
        values = np.asarray([r[key] for r in (records if subset is None else subset)], float)
        return float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else np.nan

    summary = dict(n_clusters=len(records), valid_clusters=len(valid),
                   excluded_geometry_lcs=int(((labels >= 0) & ~finite_points).sum()),
                   singleton_fraction=float(np.mean([r['n_lcs'] == 1 for r in records])) if records else np.nan,
                   invalid_center_clusters=len(records)-len(valid),
                   coincident_center_clusters=sum(r['coincident_center'] for r in records),
                   mean_radius=average('radius_mean'), mean_pair_rms=average('within_pair_rms'),
                   mean_nearest_center=average('nearest_center'),
                   mean_all_center_pairs=float(pair_sum/pair_count) if pair_count else np.nan,
                   mean_radius_over_nearest=average('radius_over_nearest'),
                   nonsingleton_radius_over_nearest=average(
                       'radius_over_nearest', [r for r in records if r['n_lcs'] > 1]))
    return records, summary


def fragmentation(truth, reco, energy, fragment_cut=0.05):
    """One row per represented truth ID; counts are NOT one-to-one matches.

    Significant fragments each contain >= fragment_cut of retained truth energy.
    Effective fragments use fractions conditional on assigned energy. Therefore
    assigned_fraction must accompany this count: one tiny surviving fragment is
    not successful reconstruction. Merge contributors are reported separately.
    """
    if not 0 < fragment_cut <= 1:
        raise ValueError('fragment_cut must be in (0,1]')
    truth, reco, energy = np.asarray(truth), np.asarray(reco), np.asarray(energy, float)
    particles, reconstructed = [], []
    for group in np.unique(truth[truth >= 0]):
        mask = truth == group
        assigned = mask & (reco >= 0)
        ids, inverse = np.unique(reco[assigned], return_inverse=True)
        overlap = np.bincount(inverse, weights=energy[assigned], minlength=len(ids))
        total, assigned_e = energy[mask].sum(), overlap.sum()
        particles.append(dict(truth_id=int(group), retained_truth_energy=float(total),
            n_reco_with_lc=len(ids), n_reco_positive_energy=int((overlap > 0).sum()),
            n_reco_significant=int((overlap >= fragment_cut*total).sum()) if total > 0 else np.nan,
            effective_fragments=float(assigned_e**2/(overlap@overlap)) if assigned_e > 0 else np.nan,
            assigned_fraction=float(assigned_e/total) if total > 0 else np.nan,
            largest_fragment_fraction=float(overlap.max()/total) if len(overlap) and total > 0 else (0. if total > 0 else np.nan)))
    known = truth >= 0
    for group in np.unique(reco[(reco >= 0) & known]):
        mask = (reco == group) & known
        ids, inverse = np.unique(truth[mask], return_inverse=True)
        overlap = np.bincount(inverse, weights=energy[mask], minlength=len(ids))
        total = overlap.sum()
        reconstructed.append(dict(reco_id=int(group), n_truth_with_lc=len(ids),
            n_truth_significant=int((overlap >= fragment_cut*total).sum()) if total > 0 else np.nan,
            dominant_truth_fraction=float(overlap.max()/total) if total > 0 else np.nan))
    return particles, reconstructed


def selected_sample(run_dir, data_dir, split, count, seed):
    """Read only selected manifest records in the requested split, with hashes."""
    from data import parse_event
    from io_utils import read_manifest
    manifest = read_manifest(run_dir/'manifest.json.gz')
    entries = manifest['events'].get(split, [])
    if not entries:
        raise ValueError(f'No {split} records in saved manifest')
    indexes = np.sort(np.random.default_rng(seed).choice(len(entries), min(count,len(entries)), replace=False))
    wanted = {int(i): entries[int(i)] for i in indexes}
    by_file = {}
    for i, entry in wanted.items():
        by_file.setdefault(entry['file'], {})[entry['line_index']] = (i,entry)
    found = {}
    for filename, lines in by_file.items():
        with gzip.open(data_dir/filename, 'rb') as stream:
            last = max(lines)
            for line_index, line in enumerate(stream):
                if line_index in lines:
                    index, entry = lines[line_index]
                    if hashlib.sha256(line).hexdigest() != entry['record_sha256']:
                        raise ValueError(f'{filename}:{line_index}: raw record fingerprint differs')
                    record = json.loads(line)
                    event, indices = parse_event(record, manifest['lc_cap'], manifest['selection_seed'])
                    if (list(event.event_id) != entry['event_id'] or event.original_nodes != entry['original_nodes']
                            or indices.tolist() != entry['selected_indices']):
                        raise ValueError('Saved event identity or LC selection differs')
                    xyz = np.array([record['layer_clusters'][key] for key in ('x','y','z')],float).T[indices]
                    found[index] = (event,entry,xyz)
                if line_index >= last:
                    break
    if set(found) != set(wanted):
        raise ValueError('Some requested manifest records were not found')
    return manifest, [found[int(i)] for i in indexes]


def write_table(path, records):
    if records:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def clean_json(value):
    if isinstance(value, dict):
        return {key:clean_json(v) for key,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float,np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def analyse_run(run_dir, data_dir, output, *, split='val', events=100, device='cuda',
                repeats=5, warmup=5, seed=42, fragment_cut=.05, pairs_per_class=512,
                weighting='energy', cache=True):
    import torch
    from data import collate, stable_seed
    from evaluate import load_model
    from io_utils import sha256
    from metrics import build_linkage, cut_tree, normalize, sample_pairs

    run_dir, data_dir, output = Path(run_dir), Path(data_dir), Path(output)
    if split not in ('val','test') or events < 1 or repeats < 1 or warmup < 0 or pairs_per_class < 1:
        raise ValueError('Invalid split or nonpositive sample/repetition/pair count')
    if not 0 < fragment_cut <= 1 or weighting not in ('energy','uniform'):
        raise ValueError('Invalid fragmentation threshold or centroid weighting')
    if not (run_dir/'PASS.json').is_file():
        raise ValueError('Choose a completed full-* run with PASS.json')
    config = json.loads((run_dir/'config.json').read_text())
    calibration = json.loads((run_dir/'evaluation/thresholds.json').read_text())
    manifest_hash = sha256(run_dir/'manifest.json.gz')
    if calibration['frozen_on'] != 'val' or calibration['manifest_sha256'] != manifest_hash:
        raise ValueError('Cutoffs must be frozen on the original validation manifest')
    if calibration['lc_cap'] != config['lc_cap']:
        raise ValueError('Calibration and config caps differ')
    manifest, sample = selected_sample(run_dir,data_dir,split,events,seed)
    if manifest['lc_cap'] != config['lc_cap'] or manifest['selection_seed'] != config['train']['seed']:
        raise ValueError('Manifest and saved config differ')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested; run in an allocated GPU job')
    kinds = ('transformer','edgeconv')
    fingerprints = {kind:sha256(run_dir/kind/'best.pt') for kind in kinds}
    models, checkpoints = {}, {}
    for kind in kinds:
        models[kind], state = load_model(run_dir/kind/'best.pt',kind,manifest_hash,config,device)
        checkpoints[kind] = int(state['epoch'])
    output.mkdir(parents=True,exist_ok=False)
    if cache:
        (output/'embeddings').mkdir()
    bf16 = config['train'].get('bf16',False) and device.type == 'cuda'
    min_size = calibration['clustering_and_scoring']['min_cluster_size']
    geometry, clusters, particles, merges, timing, pair_rows, cache_index = [], [], [], [], [], [], []

    def forward(kind, features, padding):
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
            return models[kind](features,padding)

    def timed_forward(kind, features, padding):
        if device.type == 'cuda':
            with torch.cuda.device(device):
                begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record()
                value = forward(kind,features,padding)
                end.record()
                end.synchronize()
                return value,float(begin.elapsed_time(end))
        start = perf_counter()
        value = forward(kind,features,padding)
        return value,1000*(perf_counter()-start)

    with torch.inference_mode():
        for i in range(warmup):
            event = sample[i % len(sample)][0]
            features,_,padding = collate([event],device)
            for kind in kinds:
                del_value = forward(kind,features,padding)
                del del_value
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        for sample_index,(event,entry,xyz) in enumerate(sample):
            features,_,padding = collate([event],device)  # Loading/transfer excluded from timing.
            saved = {}
            base = dict(sample_index=sample_index,run=event.event_id[0],
                        luminosityBlock=event.event_id[1],event=event.event_id[2],split=split)
            for repeat in range(repeats):
                order = kinds if (repeat+sample_index)%2 == 0 else kinds[::-1]
                for kind in order:
                    value,forward_ms = timed_forward(kind,features,padding)
                    raw = value[0,:len(event.labels)].float().cpu().numpy().copy()
                    del value
                    unit = normalize(raw)  # Normalization and device transfer excluded.
                    start = perf_counter()
                    tree = build_linkage(unit)
                    reco = cut_tree(tree,len(unit),calibration['thresholds'][kind],min_size)
                    cluster_ms = 1000*(perf_counter()-start)
                    del tree
                    timing.append(dict(**base,model=kind,repeat=repeat,selected_lcs=len(unit),
                                       forward_ms=forward_ms,clustering_ms=cluster_ms))
                    if repeat == 0:
                        saved[kind] = raw,unit,reco
            observed = eta_phi(xyz)
            for kind,(raw,unit,reco) in saved.items():
                info = dict(**base,model=kind)
                known = event.labels >= 0
                norm = np.linalg.norm(raw,axis=1)
                unit_for_geometry = unit.copy()
                unit_for_geometry[norm <= 1e-12] = np.nan
                for space,points in (('latent_unit',unit_for_geometry),('latent_raw',raw),('eta_phi',observed)):
                    for grouping,labels in (('truth',event.labels),('reco',np.where(known,reco,-1))):
                        cluster_rows,event_row = cluster_geometry(points,labels,event.energy,
                                                                 space=space,weighting=weighting)
                        prefix = dict(**info,space=space,grouping=grouping,weighting=weighting)
                        clusters.extend(dict(**prefix,**row) for row in cluster_rows)
                        geometry.append(dict(**prefix,**event_row,zero_norm_embeddings=int((norm<=1e-12).sum()),
                                             raw_norm_mean=float(norm.mean()) if len(norm) else np.nan))
                frag,merged = fragmentation(event.labels,reco,event.energy,fragment_cut)
                particles.extend(dict(**info,fragment_cut=fragment_cut,**row) for row in frag)
                merges.extend(dict(**info,fragment_cut=fragment_cut,**row) for row in merged)
                pos,neg = sample_pairs(event.labels,pairs_per_class,
                                       stable_seed('latent-pairs-v1',seed,event.event_id))
                for category,pairs in (('same_truth',pos),('different_truth',neg)):
                    valid = (norm[pairs[:,0]]>1e-12)&(norm[pairs[:,1]]>1e-12) if len(pairs) else np.array([],bool)
                    p = pairs[valid]
                    values = np.linalg.norm(unit[p[:,0]]-unit[p[:,1]],axis=1)
                    pair_rows.append(dict(**info,category=category,n_sampled=len(pairs),n_valid=len(p),
                        mean_distance=float(values.mean()) if len(values) else np.nan,
                        median_distance=float(np.median(values)) if len(values) else np.nan,
                        p95_distance=float(np.quantile(values,.95)) if len(values) else np.nan))
                if cache:
                    filename = f'embeddings/event_{sample_index:04d}_{kind}.npz'
                    np.savez_compressed(output/filename,raw_embeddings=raw,unit_embeddings=unit,
                                        truth=event.labels,reco=reco,energy=event.energy,xyz=xyz,
                                        event_id=np.asarray(event.event_id),selected_indices=np.asarray(entry['selected_indices']))
                    cache_index.append(dict(**info,file=filename))
            print(f'{split}: {sample_index+1}/{len(sample)} events, {len(event.labels)} LCs',flush=True)

    for kind in kinds:
        if fingerprints[kind] != sha256(run_dir/kind/'best.pt'):
            raise RuntimeError('Checkpoint fingerprint changed during diagnostics')
    for name,records in [('cluster_geometry',clusters),('event_geometry',geometry),('truth_fragmentation',particles),
                         ('reco_merging',merges),('timing_samples',timing),('truth_pair_distances',pair_rows),
                         ('embedding_index',cache_index)]:
        write_table(output/f'{name}.csv',records)
    timing_summary = []
    for kind in kinds:
        part = [row for row in timing if row['model']==kind]
        row = dict(model=kind,checkpoint_epoch=checkpoints[kind],events=len(sample),
                   repeats=repeats,batch_size=1)
        for key in ('forward_ms','clustering_ms'):
            values = np.asarray([r[key] for r in part])
            for stat,value in [('mean',values.mean()),('median',np.median(values)),('p95',np.quantile(values,.95))]:
                row[f'{key}_{stat}'] = float(value)
        timing_summary.append(row)
    metadata = dict(kind='posttraining_geometry_fragmentation_and_component_timing',
        run_dir=str(run_dir.resolve()),data_dir=str(data_dir.resolve()),split=split,lc_cap=config['lc_cap'],
        config=config,manifest_sha256=manifest_hash,checkpoint_sha256=fingerprints,checkpoint_epochs=checkpoints,
        script_sha256=sha256(Path(__file__)),thresholds=calibration['thresholds'],
        sample_events=len(sample),sample_seed=seed,sample_entries=[entry for _,entry,_ in sample],
        device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        precision='bf16' if bf16 else 'float32',batch_size=1,warmup_per_model=warmup,repeats=repeats,
        centroid_weighting=weighting,fragment_cut=fragment_cut,pairs_per_class=pairs_per_class,
        geometric_reference='Truth-labelled observed LCs; not independent simulation-hit or particle positions',
        timing_excludes='I/O, transfer, embedding normalization, geometry/fragmentation diagnostics; no loss/backward',
        clustering_includes='CPU cosine pair distances, average linkage and frozen-cutoff tree extraction',
        geometry_aggregation='Equal clusters per event; plotting should then average events equally',
        unknown_truth='Inputs and clustering include unknowns; geometric reco-vs-truth comparison uses known LCs only',
        undefined_values='CSV nan; JSON null. Check invalid/coincident-centre and singleton counts.',
        timings=timing_summary,cache_embeddings=cache)
    (output/'summary.json').write_text(json.dumps(clean_json(metadata),indent=2,allow_nan=False)+'\n')
    (output/'DIAGNOSTICS_PASS.json').write_text(json.dumps(dict(complete=True,split=split,events=len(sample)))+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--split',choices=('val','test'),default='val')
    parser.add_argument('--events',type=int,default=100)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--fragment-cut',type=float,default=.05)
    parser.add_argument('--pairs-per-class',type=int,default=512)
    parser.add_argument('--weighting',choices=('energy','uniform'),default='energy')
    parser.add_argument('--no-cache',action='store_true')
    args = parser.parse_args()
    options = vars(args).copy()
    options['cache'] = not options.pop('no_cache')
    # Keep CPU clustering thread use consistent in an allocated job.
    import torch
    torch.set_num_threads(4)
    result = analyse_run(args.run_dir,args.data_dir,options.pop('output_dir'),
                         **{k:v for k,v in options.items() if k not in ('run_dir','data_dir')})
    print(json.dumps(result['timings'],indent=2))


if __name__ == '__main__':
    main()
