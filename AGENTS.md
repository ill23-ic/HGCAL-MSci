# Repository layout

- Active benchmark code and tests: `current/attention_edgeconv_benchmark/`.
- Earlier current-work baselines: `current/baseline/`, `current/pilot/`,
  `current/run_baseline.py`, `current/run_pilot.py`.
- Shared baseline/pilot utilities: `current/hgcal_lab/` and `current/hgcal_eval/`,
  moved from `devin/` on 30 November 2026. Keep them side by side; `hgcal_lab`
  locates `hgcal_eval` by relative path.
- Inherited handoff notes and earlier scripts: `devin/`.
- Ignored repository-root `local/`, environments, outputs and historical artifacts
  must remain in place. The inherited wrapper keeps its defaults rooted there.
- Do not infer HPC paths from this local layout. No remote migration is implied.
- Preserve dated report contents and source snapshots. See root README and
  `current/REORGANISATION.csv` for the 27 November 2026 path map.

Run benchmark checks with the existing interpreter, without installing packages:
`python current/attention_edgeconv_benchmark/run.py test -v`.
Inside the benchmark, runtime source is in `src/`, plans in `configs/`, tests in
`tests/`, PBS helpers in `scripts/hpc/` and guides in `docs/`.
Follow the parent workspace's project-management reporting requirements.
