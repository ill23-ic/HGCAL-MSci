"""Bounded validation snapshots for extension-aware training; no test access.

Selection covers each represented truth multiplicity and LC-count tercile,
round-robin. It is a deliberately stratified diagnostic sample, not an unbiased
estimate of validation performance. All LCs in a selected event are retained.
"""
from time import perf_counter

import numpy as np
import torch

from data import collate, stable_seed
from io_utils import write_csv, write_json, sha256
from latent_diagnostics import cluster_geometry, clean_json, fragmentation
from metrics import normalize, sample_pairs, cosine_scores, roc_auc, build_linkage, cut_tree


def diagnostic_indices(events, count, seed=42):
    if count <= 0:
        return []
    # Ranks rather than numeric quantiles keep tied sizes deterministic.
    order = sorted(range(len(events)), key=lambda i: (events[i].original_nodes, events[i].event_id))
    bins = {}
    for rank, i in enumerate(order):
        key = (events[i].original_truth_showers, min(2, 3 * rank // len(events)))
        bins.setdefault(key, []).append(i)
    for values in bins.values():
        values.sort(key=lambda i: (stable_seed('diagnostic-event-v1', seed, events[i].event_id), events[i].event_id))
    selected = []
    while len(selected) < min(count, len(events)):
        for key in sorted(bins):
            if bins[key]:
                selected.append(bins[key].pop(0))
                if len(selected) == min(count, len(events)):
                    break
    return sorted(selected)


def embedding_summary(raw, labels, seed):
    unit = normalize(raw)
    norms = np.linalg.norm(raw, axis=1)
    centered = unit.astype(float) - unit.mean(axis=0) if len(unit) else unit.astype(float)
    spectrum = np.linalg.eigvalsh(centered.T @ centered / max(1, len(unit)))
    spectrum = np.maximum(spectrum, 0)
    mass = spectrum.sum()
    probabilities = spectrum[spectrum > 0] / mass if mass > 0 else np.array([])
    positive, negative = sample_pairs(labels, 2048, seed)
    pos, neg = cosine_scores(unit, positive), cosine_scores(unit, negative)
    known, counts = np.unique(labels[labels >= 0], return_counts=True)
    result = dict(n_lcs=len(labels), n_labelled=int((labels >= 0).sum()),
        truth_showers=len(known), valid_supcon_anchors=int(counts[counts > 1].sum()),
        norm_mean=float(norms.mean()) if len(norms) else None,
        norm_min=float(norms.min()) if len(norms) else None,
        norm_max=float(norms.max()) if len(norms) else None,
        zero_norm_lcs=int((norms <= 1e-12).sum()),
        unit_covariance_trace=float(mass),
        unit_effective_rank=float(np.exp(-(probabilities * np.log(probabilities)).sum())) if mass > 1e-15 else 0.,
        positive_pairs=len(pos), negative_pairs=len(neg), cosine_auc=roc_auc(pos, neg))
    for name, values in [('positive_cosine', pos), ('negative_cosine', neg)]:
        for q in (10, 50, 90):
            result[f'{name}_p{q}'] = float(np.percentile(values, q)) if len(values) else None
    return result, positive, negative


@torch.inference_mode()
def snapshot(model, events, entries, indices, output, *, epoch, device, seed,
             check_stop, checkpoint=None, threshold=None):
    """One-event inference with full LC arrays; preserves training mode and RNG.

    No quadratic pair matrix unless a final, already frozen cutoff is supplied.
    Geometry uses arithmetic cluster centres (unit centres are not renormalized).
    Both uniform and energy-weighted geometry are saved, explicitly labelled.
    """
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    was_training = model.training
    rows, groups, fragments, merges = [], [], [], []
    files = []
    model.eval()
    try:
        for i in indices:
            check_stop()
            event, entry = events[i], entries[i]
            features, _, padding = collate([event], device)
            raw = model(features, padding)[0, :len(event.labels)].float().cpu().numpy()
            if not np.isfinite(raw).all():
                raise ValueError('Nonfinite diagnostic embedding')
            unit = normalize(raw)
            summary, positive, negative = embedding_summary(raw, event.labels,
                stable_seed('diagnostic-pairs-v1', seed, event.event_id))
            identity = dict(run=event.event_id[0], lumi=event.event_id[1], event=event.event_id[2])
            row = {**identity, 'epoch': epoch, 'original_nodes': event.original_nodes,
                   'original_truth_showers': event.original_truth_showers, **summary}
            arrays = dict(raw=raw, unit=unit, features=event.features, energy=event.energy,
                truth=event.labels, selected_indices=np.asarray(entry['selected_indices']),
                event_id=np.asarray(event.event_id), positive_pairs=positive, negative_pairs=negative)
            for space, points in [('raw', raw), ('unit', unit)]:
                for weighting in ('uniform', 'energy'):
                    clusters, geometry = cluster_geometry(points, event.labels, event.energy, weighting=weighting)
                    row.update({f'truth_{space}_{weighting}_{k}': v for k, v in geometry.items()})
                    groups.extend({**identity, 'space': space, 'weighting': weighting, **c} for c in clusters)
            if threshold is not None:
                reco = cut_tree(build_linkage(unit), len(unit), threshold, 1)
                arrays['reco'] = reco
                particle, reconstructed = fragmentation(event.labels, reco, event.energy)
                fragments.extend({**identity, **v} for v in particle)
                merges.extend({**identity, **v} for v in reconstructed)
            file = output / f'event_{i:05d}.npz'
            np.savez_compressed(file, **arrays)
            files.append({'file': file.name, 'sha256': sha256(file), 'entry': entry})
            rows.append(row)
    finally:
        model.train(was_training)
    write_csv(output / 'events.csv', rows)
    if groups:
        write_csv(output / 'truth_geometry.csv', groups)
    if fragments:
        write_csv(output / 'fragmentation.csv', fragments)
    if merges:
        write_csv(output / 'merges.csv', merges)
    write_json(output / 'SNAPSHOT.json', clean_json(dict(epoch=epoch, checkpoint=checkpoint,
        frozen_cosine_cutoff=threshold, files=files, seconds=perf_counter()-start,
        inference_batch_size=1, test_records_opened=False,
        selection='truth multiplicity x original-LC-count rank tercile; deterministic round-robin',
        scope='stratified development-validation diagnostics; not population performance; all selected-event LCs',
        geometry='arithmetic truth centres; raw and unit; uniform and energy weights; no centre renormalization')))
