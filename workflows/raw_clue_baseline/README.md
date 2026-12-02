# Raw-coordinate CLUE baseline

Start with `python run.py raw-clue --help` from repository root.
`run_raw_clue.py` orchestrates the baseline. The adapter to CaloEmbed is in
`caloembed_adapter.py`, HDF5 validation in `hdf5_schema.py`, and synthetic
fixture generation in `synthetic_hdf5.py`.

This is a thin adapter around external [CaloEmbed at e4eeb293](https://github.com/mmarriot/CaloEmbed/tree/e4eeb293a71e35a403884183c32b0d2e194581d4). It contains no copied CaloEmbed implementation. It invokes Max's HDF5 loader, raw coordinate passthrough, CLUEstering wrapper, `metrics/physics.py`, and `run_pipeline.main` table writer. No training or new clustering algorithm is involved.

Run commands from the `HGCAL-MSci` repository root. The checkout lives on local branch `baseline/reproducible-cluestering`, based on PR #1's `2e04ac9` to reuse its identity and prediction contracts. Remote PRs #1 and #2 are untouched. The six requested reset documents were read at PR #2's `6a61ad9`; that documentation branch is not merged here.

## Environment

Reuse the existing recorded environment first. The following is the historical
8 November setup recipe; it is not an instruction to create another environment.


Python 3.11, a C++20-capable compiler, Boost >=1.75, and the pinned Python dependencies are required. Keep the external checkout outside this repository because CaloEmbed has no declared licence. This task authorizes using it locally; redistribution/licensing and production data provenance still require the relevant owners' confirmation. On this Mac, create the venv first, then use the Mac build recipe below before the final requirements install.

```bash
git clone https://github.com/mmarriot/CaloEmbed.git ../external/CaloEmbed
git -C ../external/CaloEmbed checkout e4eeb293a71e35a403884183c32b0d2e194581d4
python3.11 -m venv .venv
.venv/bin/python -m pip install -r workflows/raw_clue_baseline/requirements.txt
```

On this arm64 Mac, Apple's Clang 14 and Conda's existing Boost 1.73 are too old. A local build prefix avoids changing system packages:

```bash
conda create -p "$PWD/.clue-build" --override-channels -c conda-forge \
  libboost-devel=1.86 clangxx_osx-arm64=19 -y
CXX="$PWD/.clue-build/bin/arm64-apple-darwin20.0.0-clang++" \
CXXFLAGS='-D_LIBCPP_DISABLE_AVAILABILITY' \
  .venv/bin/python -m pip install CLUEstering==2.14.0 \
  --config-settings="cmake.define.BOOST_ROOT=$PWD/.clue-build" \
  --config-settings=cmake.define.Boost_NO_BOOST_CMAKE=ON \
  --config-settings="cmake.define.CMAKE_CXX_COMPILER=$PWD/.clue-build/bin/arm64-apple-darwin20.0.0-clang++" \
  --config-settings="cmake.define.CMAKE_MODULE_LINKER_FLAGS=-L\"$PWD/.clue-build/lib\"" \
  --config-settings="cmake.define.CMAKE_INSTALL_RPATH=$PWD/.clue-build/lib" \
  --config-settings=cmake.define.CLUE_NATIVE_ARCH=OFF
.venv/bin/python -m pip install -r workflows/raw_clue_baseline/requirements.txt
# CMake's installed rpath invalidates the build-time ad-hoc signature on arm64.
for lib in .venv/lib/python3.11/site-packages/CLUEstering/lib/*.so; do
  codesign --force --sign - "$lib"
done
```

The availability define follows [Conda's documented guidance for its own modern libc++ with an older Apple SDK](https://conda-forge.org/docs/maintainer/knowledge_base/#newer-c-features-with-old-sdk). The build explicitly links the local libc++ runtime and records its rpath. Keep `.clue-build` in place on this Mac. This source build uses no native-architecture optimization. The environment lock and build log accompany the local example.

`requirements.txt` pins the primary dependencies; `requirements.lock.txt` also freezes the transitive Python dependencies actually tested here. After building CLUEstering, use the lock file in place of `requirements.txt` for that exact environment. Do not inherit the system site-packages: the base Conda NumPy on this machine is incomplete.

`external.compatible_clue` scopes an in-memory facade to CaloEmbed's wrapper. For **CLUEstering 2.14.0 only**, it passes `(dc,rhoc,do,dm)` and omits the removed `ppbin`; it also omits the removed `block_size` keyword when calling `run_clue`. Requested `ppbin=128` and `block_size=1024` remain recorded but have no effect in this version. Kernel `flat [0.5]`, weighted Chebyshev metric, physical coordinates and original energy weights pass through unchanged. Other CLUEstering releases are rejected. An integration test compares adapter labels with a direct call to installed CLUEstering. No upstream files are edited.

## One-command experiment

After setup, for an approved real HDF5 directory:

```bash
.venv/bin/python run.py raw-clue --data /approved/path/to/hdf5 \
  --output local/raw-real-100 --max-events 100 --backend 'cpu serial' \
  --verify-reference
```

Pass `--caloembed /absolute/external/CaloEmbed` if the checkout is elsewhere. The output directory must be empty; choose a new name for each run. `--max-events -1` evaluates every event; `--max-files` optionally caps the sorted file list. The default CPU serial backend is explicit; runtime backend fallback is inherited from Max, and the effective backend is recorded per event. No test/tuning split is invented: these are evaluation files, with **no tuning**. For later learning experiments, first allocate disjoint training/validation/test files and use this frozen evaluation selection.

With no real dataset, the complete synthetic correctness experiment is:

```bash
PYTHONPATH=workflows .venv/bin/python -m raw_clue_baseline.synthetic_hdf5 local/synthetic-input
.venv/bin/python run.py raw-clue --data local/synthetic-input \
  --output local/synthetic-baseline --synthetic --max-events 4 --verify-reference
```

The fixture writer refuses to overwrite an existing fixture. Four deliberately simple events exercise separated, merged and fragmented geometry plus 60/40 LC sharing. Each has 12 LCs; they are **not evidence of scientific performance**. Both the CLI flag and the HDF5 `data_kind=SYNTHETIC` attribute must agree.

## How the experiment works

1. Select files lexically and events by ordinal. Validate **all** event boundaries and truth associations in each selected file. Require finite float32 `(N,3)` coordinates, positive float32 `(N,)` energies, CP arrays, consistent LC/CP/COO offsets and event counts, local index ranges, unique LC/CP pairs, positive fractions summing to <=1 (1e-5 tolerance), and stored argmax consistency (lower CP wins ties). The float32 requirement preserves exact energies through the existing replay store. Real inputs also require `300 <= |z| <= 550` cm and eta/z sign consistency. The envelope is a sanity check, not proof of detector provenance. PDG IDs are retained without assuming a particular particle production.
2. Freeze selected file SHA256s and every compact LC index using PR #1's `SplitManifest` and `SelectionManifest`. No LC subsampling. The HDF5 schema lacks CMS run/lumi/event numbers and pre-compaction ROOT LC indices. `file#ordinal@0/0/ordinal` uses explicitly positional placeholders; source hashes disambiguate content. It never claims to recover absent physical IDs.
3. Invoke Max's raw transform: `coords (N,3) = (x,y,z)` in cm, `weights (N,) = original LC energy` in GeV. Run established CLUEstering with the pinned checkout's `configs/raw.yaml`: `dc=1.0517, rhoc=2.2232, do=7.5475, dm=3.0353`, weighted Chebyshev `[1,1,0.1043]`, flat kernel `[0.5]`. This **ratio_min** point supersedes the older `dc=1.1784...` configuration still mentioned in parts of the reset docs. Do not use the old 99,700-event summary as this run's target.
4. Let CaloEmbed write its unchanged primary metrics and summary. Save an existing-format `PredictionStore` containing raw coordinates, energies, truth, predictions and original compact indices; save sparse fractions and CP metadata in numbered `truth/*.npz` files in the same event order. A Transformer can later supply `(N,d)` embeddings on exactly these ordered indices, then use the same readout/scorer contract.
5. `--verify-reference` repeats the external pipeline directly on the frozen events, without the capture/export hook. It demands identical per-LC labels and exact equality of all three metric tables (excluding measured timing). This verifies that instrumentation preserves the upstream pipeline, **not an independent scientific replication**. Runtime failures/skipped events abort successful completion. File hashes are rechecked at the end.

## Exact primary metric definitions

Reco objects have >=3 LCs and labels >=0. For each object, CaloEmbed matches the CP maximizing `sum(E_i**2)` among its dominant-label LCs. The score is `1 - matched_sum_E_squared / total_sum_E_squared`; pure means **strictly** `<0.2`. CP ties choose the lower index. `mean_purity` pools flags over **reco objects**, rewarding fragmentation.

For every CP, efficiency is the energy in **all** valid objects matched to it divided by the energy in all its dominant-label LCs. The matching object need not pass the purity threshold. Efficient means `>=0.5`; a CP with no dominant LCs has efficiency zero. `mean_efficiency` pools flags over **all CPs**. Fragmentation can leave efficiency unchanged.

`mean_number_ratio` is the mean over **(event, signed PDG-ID)** rows of `n_reco_matched_to_that_type / n_sim_of_that_type`, exactly as `run_pipeline.py` writes it. It is not the event-wise `compute_number_ratio` average or a ratio of pooled totals. The desired ratio is 1. No summary is compared against Max's full-sample averages as reproduction evidence.

These are dominant-CP/full-energy **LC-level proxies**, not official CMSSW associator scores. Fully unassociated LCs were removed upstream; `n_noise_lc` is preserved for accounting, but a genuine noise/pileup fake rate cannot be measured.

## Fraction-aware extension (separate, not a primary result)

`f_ic = coo_fraction` is the CaloParticle's fraction of LC energy, equal to `1/vertices_multiplicity`. It need not be an equal split. Use every COO edge, including minority shares: `E_ic=f_ic*E_i`, CP denominator `sum_i f_ic*E_i`, residual non-CP energy `(1-sum_c f_ic)*E_i`. Do not normalize away that residual.

One explicit secondary **LC-level squared-difference proxy** would use `s_F(R,c)=sum_{i in R} (1-f_ic)^2 E_i^2 / sum_{i in R} E_i^2`, with absent edges meaning `f=0`. Match to minimum `s_F`, then sum `f_ic E_i` inside all objects matched to c for efficiency. This reduces to the hard score for binary truth. Merely substituting `f*E` in the overlap numerator defines a different score and should have a different name. Neither is asserted to reproduce a rechit-level CMS associator.

Hand example: three LCs with energies `[2,1,1]`, CP0 fractions `[.6,1,1]`, CP1 fractions `[.4,0,0]`. One reco containing all three has hard score 0, but `s_F(R,CP0)=.64/6=8/75`. CP0 fractional LC energy is 3.2 and CP1's is .8. The stored sparse fractions support such a future scorer without changing the primary reproduction metric. This extension is documented and checked algebraically, not reported as a measured extra metric.

## Extracted runtime dependencies

The runner imports `Event` and manifests from root `hgcal/data/` and the
workflow-local `prediction_store.py`. It no longer depends on `shared/`.
Data transforms and the `hgcal_lab.selection` seed namespace remain byte-identical
to the historical implementation. Prediction shards remain readable in both
directions; new indexes declare the actual pinned CaloEmbed scoring protocol,
not historical grouping-lab ARI conventions. The upstream pipeline still owns loading/clustering/table writing. Inside its
first scoring pass, a scoped adapter now calls `hgcal.metrics.caloembed` scorers;
the direct reference pass uses unpatched upstream functions. The adapter restores
both functions on exit, including exceptions. New exports record the metric
version, thresholds and scoring protocol.

For a fresh checkout or import-only source export, include root `run.py`,
`hgcal/__init__.py`, `hgcal/data/`, `hgcal/metrics/` and this complete workflow directory.
`source_files()` enumerates the Python closure used in code hashes; root tests
exercise help from an isolated export, not a full pipeline run. Full raw execution
still requires local Git metadata for code provenance, a clean pinned external
checkout and the recorded native/HDF5 dependencies. No existing HPC checkout or
archived release is modified by this extraction.

## Outputs and tests

`summary.json`, `objects.parquet`, `efficiency.parquet`, `events.parquet` retain upstream metrics. The tables add input keys/hashes and a data-kind label. `files.json`, `selection.jsonl`, `config.yaml`, `reproducibility.json`, `predictions/`, `truth/`, `event_*.png`, and optional `upstream_reference/` and `reference_comparison.json` make the run reviewable. Completion is indicated only by `reproducibility.json` with `status=complete`; incomplete outputs are not successful experiments. The manifest records both code commit and source hashes so an uncommitted adapter is not misrepresented as committed code.

```bash
.venv/bin/python -m pytest -q workflows/raw_clue_baseline/tests
python -m unittest discover -s tests -v
PYTHONPATH=../external/CaloEmbed .venv/bin/python -m pytest -q \
  ../external/CaloEmbed/tests/test_physics.py \
  ../external/CaloEmbed/tests/test_preprocessing.py -m 'not integration'
```

The suite covers exact perfect/merged/fragmented expectations, shared fractions, threshold boundaries, dropped objects, malformed/missing event and LC identities, changed selection, synthetic labelling, direct-package compatibility and CLI input-to-output execution. Tests use synthetic fixtures only. See `REPORT.md` for executed results and the access blocker.
