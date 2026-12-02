# Repository working instructions

- Start with README.md and docs/CODE_MAP.md. Name workflows by their operation.
- Main application: workflows/embedding_benchmark/ (follow its AGENTS.md).
- Raw external CaloEmbed adapter: workflows/raw_clue_baseline/.
- Margin-trained coordinates plus hard CLUE: workflows/learned_coordinates_clue/.
- Shared libraries: shared/hgcal_lab/ and shared/hgcal_eval/. Keep them siblings;
  hgcal_lab locates hgcal_eval by relative path. Preserve Python import identities.
- Historical wrapper/notes: archive/clueeee_reproduction/. Development-machine
  scripts: archive/grouping_lab_experiments/. Preserve dated reports, notebook
  outputs, historical maps and immutable scientific run evidence.
- Root run.py is the workflow menu; options pass through without changing cwd.
- Do not move ignored local/, environments, caches, data, results or snapshots.
  The original wrapper keeps its defaults under repository-root local/.
- No remote migration follows from this layout. Preserve historical remote paths.
- Inspect Git status and preserve local changes. Do not commit or push unless asked.
- Path maps: docs/history/layout_2026-12-01.csv followed by
  docs/history/naming_refinement_2026-12-01.csv. See docs/CODE_MAP.md.
- Follow the parent workspace's reporting requirements.

Use an existing interpreter: python run.py embedding test -v.
