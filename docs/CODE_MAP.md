# Code map

## Choose by the question

| Question | Root command |
|---|---|
| Compare encoders on the same objective, events and readout? | `python run.py embedding train-pair ...` |
| Train controlled variants, resume or compare frozen readouts? | `python run.py embedding experiments ...` |
| Plan the uncapped epoch/dimension/depth campaign? | `python run.py embedding uncapped-sweep ...` |
| Compare pure CLUE and common CLUE on frozen embeddings? | `python run.py embedding pure-clue ...` |
| Train/evaluate Max GeoTransformer with CLUE? | `python run.py embedding max-geo-clue ...` |
| Train/evaluate the SpatialTransformer with CLUE? | `python run.py embedding spatial-clue ...` |
| Train/evaluate the benchmark Transformer with eta/phi inputs and CLUE? | `python run.py embedding eta-phi-clue ...` |
| Write multiplicity-stratified metrics and plots for a completed run? | `python run.py embedding eval-outputs ...` |
| Run external CaloEmbed's raw HDF5 reference? | `python run.py raw-clue ...` |
| Train local-attention 3D coordinates with margin loss, then hard CLUE? | `python run.py learned-clue ...` |
| Run the earlier independent grouping framework? | `python run.py grouping-lab ...` |
| Inspect the original supplied-code wrapper? | `python run.py original-reproduction ...` |

Append --help for options. Root commands preserve the caller's cwd. Existing
PBS/source-release recipes start in workflows/embedding_benchmark/.

## Actual dependencies

```text
run.py
├── embedding → workflows/embedding_benchmark/run.py
│   └── own src/, configs/, tests/, scripts/, tools/ and docs/
├── raw-clue → workflows/raw_clue_baseline/
│   ├── hgcal/data/ (contracts and manifests); own prediction_store.py
│   └── external pinned CaloEmbed checkout (not vendored)
├── learned-clue → workflows/learned_coordinates_clue/
│   ├── hgcal/data/ (contracts and manifests); own local_attention.py including kNN
│   └── installed native CLUEstering
├── grouping-lab → archive/grouping_lab/hgcal_lab/ → archive/grouping_lab/hgcal_eval/
└── original-reproduction → archive/clueeee_reproduction/train.py
    └── supplied code under ignored local/
```

The embedding benchmark also has optional external Max/CLUE integrations; see
its [architecture](../workflows/embedding_benchmark/docs/ARCHITECTURE.md). Its
models/training/evaluator are separate from the shared lab. These evaluators have
different scientific definitions and are not interchangeable.

## Shared metrics and compatibility boundaries

`hgcal/metrics/` serves raw CLUE, learned-coordinate diagnostics and new
Max/pure-CLUE comparisons. `src/shared_package.py` locates its sources in checkouts
and standalone releases. The release builder copies and hashes them using only
the standard library. P2 and export indexing can import the reference loader
without loading the shared scorers.
Each metric has its own flat module; `hgcal/metrics/catalog.py` maps every output
key to its module and definition, and the former family modules re-export them.
`hgcal.metrics.evaluate_event()` returns scores, protocol settings,
metric version and diagnostic tables. The README describes conventions and
`python -m unittest discover -s tests/metrics -v` checks parity with old sources.
Pinned benchmark modules and existing source-only releases are unchanged.
Raw/learned data contracts and manifests live in `hgcal/data/`. The active
selection reader checks source hashes when available and preserves the file format.
The workflows now own `prediction_store.py` and `local_attention.py`. Both expose
`source_files()` closures, tested as isolated source-only exports. Eligible metric callers are now migrated and the old sibling packages are under
`archive/grouping_lab/`. Exact-resume CORE sources and P0/P1/P2 release callers
remain frozen intentionally; do not replace their imports or update their pins.

## Find an implementation

| I want to change | Look here |
|---|---|
| Benchmark event loading, encoders, training or metrics | `workflows/embedding_benchmark/src/` |
| Transformer sweep, job specifications or resource profiling | `uncapped_transformer_sweep.py`, `experiment_job_specs.py`, `profile_training_resources.py` in benchmark `src/` |
| CLUE or Max comparison and export checks | `clue_comparison_runs.py` and `comparison_export_index.py` in benchmark `src/` |
| Raw HDF5 validation and adapter to CaloEmbed | `hdf5_schema.py` and `caloembed_adapter.py` in `workflows/raw_clue_baseline/` |
| Local attention and hard CLUE workflow | `workflows/learned_coordinates_clue/train_and_cluster.py` and its own `local_attention.py` |
| Active LC contract, JSONL I/O and frozen manifests | `hgcal/data/` |
| SpatialTransformer model | `spatial_transformer.py` in benchmark `src/` |
| Eta-phi Transformer model | `eta_phi_transformer.py` in benchmark `src/` |
| Find or add a metric definition | `hgcal/metrics/catalog.py`, then the module it names |
| Reconstruction counts, latent geometry and multiplicity plots | `reco_counts.py`, `latent_spread_ratio.py`, `latent_cosine_ratio.py`, `geometry.py`, `multiplicity.py` and `multiplicity_plots.py` in `hgcal/metrics/`; `eval_outputs.py` in benchmark `src/` |
| Agglomerative clustering | `hgcal/clustering/agglomerative.py` |
| Raw prediction shard I/O | `workflows/raw_clue_baseline/prediction_store.py` |
| Test one workflow or configure its PBS jobs | Workflow `tests/` and, where applicable, `scripts/hpc/` |
| Build a source release or inspect the November campaigns | Benchmark `tools/` |
| Inspect old grouping-lab experiments | [archive/grouping_lab_experiments/](../archive/grouping_lab_experiments/) |

The [benchmark source map](../workflows/embedding_benchmark/docs/ARCHITECTURE.md)
identifies the files retained under their original names for replay and resume.

## Naming rules

1. Workflow folders describe operations, rather than dates, authors or maturity
   words such as current, next, tonight and pilot.
2. A workflow owns its source, tests, configs, dependencies and operating guides.
   The main benchmark's systematic internal layout stays intact.
3. Shared names remain stable Python import identities. Their guide explains
   responsibility and consumers; do not rename packages merely for appearance.
4. Pinned source filenames/hashes retain their reproducibility meaning. Clear
   command aliases improve navigation without rewriting those identities.
5. Dates, actual run IDs and configuration/code identities belong in run records.

## Move maps

- [1 December functional layout](history/layout_2026-12-01.csv): each previously
  tracked file, destination and hash before path/reference edits.
- [Final naming pass](history/naming_refinement_2026-12-01.csv): subsequent moves
  and the source hashes before the associated import and documentation edits.
- [27 November layout](history/layout_2026-11-27.csv): preserved historical map.
- [Benchmark internal map](../workflows/embedding_benchmark/docs/REORGANISATION.csv).

Ignored runtime files remain at original paths, so old source folders may still
contain caches. They are not part of the tracked source layout. HPC locations,
scientific results and frozen source releases remain unchanged.
