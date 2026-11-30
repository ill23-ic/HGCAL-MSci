# Current HGCAL work

- **Main workflow:** [Transformer–EdgeConv benchmark](attention_edgeconv_benchmark/README.md),
  including [complete experiment runs](attention_edgeconv_benchmark/docs/COMPLETE_RUNS.md),
  [Transformer continuation study](attention_edgeconv_benchmark/docs/TRANSFORMER_STUDY.md),
  CLUE readout, objectives, geometry and resource profiling.
- **Raw-coordinate reference:** [CaloEmbed baseline](baseline/README.md), launched from
  repository root with `python current/run_baseline.py ...`.
- **Earlier learned-coordinate experiment:** [hard-CLUE pilot](pilot/README.md), launched
  from repository root with `python current/run_pilot.py ...`.

The benchmark separates source, tests, configuration, scripts and documentation.
Commands in its guides run from
`current/attention_edgeconv_benchmark/`. Absolute HPC paths describe the separate
remote layout and were not rewritten by the local cleanup.

Baseline/pilot commands run from repository root. Their shared utilities live in
`hgcal_lab/` (with `hgcal_eval/` beside it) and are imported by the entry-point
scripts. Source provenance
records include those shared dependencies. Environment and generated-output paths
remain rooted at repository-root `local/`; no environment was moved or installed.

Dated `REPORT.md` files retain their original text and path references. For current
commands use the adjoining README and the [repository guide](../README.md).
