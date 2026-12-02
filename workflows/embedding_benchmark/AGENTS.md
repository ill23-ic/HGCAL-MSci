# Benchmark layout

- Work from this directory, containing `run.py`.
- Runtime modules: `src/`; CPU tests: `tests/`; plans: `configs/`.
- PBS/environment/submission scripts: `scripts/hpc/`; historical sweep recipes:
  `scripts/sweeps/` and `scripts/sweeps_round2/`.
- Documentation: `docs/`; source-only packaging: `tools/`.
- Use `python run.py test -v` in the existing environment. Direct unittest discovery
  needs `PYTHONPATH=src` and `-s tests`.
- Preserve the six core file hashes pinned in `configs/transformer_study_plan.json`.
  Do not update the pins merely to silence a provenance failure.
- Keep historical results, checkpoints and releases immutable. This local layout
  does not change any existing HPC working directory or environment path.
- Update the parent workspace status and restructuring log after substantive work.
