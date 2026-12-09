# Repository working instructions

- Start with README.md and docs/CODE_MAP.md. Name workflows by their operation.
- Main application: workflows/embedding_benchmark/ (follow its AGENTS.md).
- Raw external CaloEmbed adapter: workflows/raw_clue_baseline/.
- Margin-trained coordinates plus hard CLUE: workflows/learned_coordinates_clue/.
- Active data contracts/manifests: hgcal/data/. Preserve the hgcal_lab.selection
  RNG namespace. Raw owns prediction_store.py; learned owns local_attention.py
  including knn_indices. Neither workflow imports the historical lab packages.
- Historical grouping libraries: archive/grouping_lab/hgcal_lab/ and archive/grouping_lab/hgcal_eval/. Keep
  them siblings for grouping-lab; preserve their Python import identities.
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
The uv environment (uv sync --frozen) pins torch 2.1.2, numpy 1.25.1 and scipy 1.11.1.
Add dependencies with uv add. Before finishing a Python change run
.venv/bin/ruff check ., .venv/bin/ruff format --check . and .venv/bin/ty check.
Hash-pinned sources and archive/ are excluded in pyproject.toml; never format them.
New code is fully typed; ty findings in it are errors.

Agglomerative clustering is in hgcal/clustering/. Shared metrics are in hgcal/metrics/,
one flat module per metric (no subpackages: raw/learned closures glob *.py), each
listed in hgcal/metrics/catalog.py; tests/metrics/test_catalog.py enforces this. Raw and learned workflows and new
Max/pure-CLUE comparisons use them. Preserve the 13 exact-resume source files
listed by next_experiments.CORE and the existing P0/P1/P2 release callers; these
intentionally retain frozen metrics. Future benchmark builds include hgcal/.
From repository root: python -m unittest discover -s tests/metrics -v.
Set CALOEMBED_PATH to require comparison with a clean checkout at the pinned
commit; otherwise that comparison skips only if the default checkout is absent.
Keep benchmark core files frozen, including metrics.py and evaluate.py. Future
caller migrations must first include hgcal/ in standalone release closures.
Data extraction parity, store cross-reading, encoder state/gradient parity and
isolated raw/learned source closures: python -m unittest discover -s tests -v.
Native raw integration still requires h5py, pyarrow and CLUEstering; do not install
or hydrate the old .venv merely to run it. Reuse an already compatible environment.
