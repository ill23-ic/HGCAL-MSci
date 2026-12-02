# Baseline delivery record — 8 November 2026

Status: **no real-data baseline has been reproduced**. The local implementation
and execution evidence below are agent-generated; they are not supervisor or
student sign-off. See [README.md](README.md) for the executable pipeline and
definitions.

## Implemented

- Local branch `baseline/reproducible-cluestering`, based on PR #1's `2e04ac9`,
  reusing its `SplitManifest`, `SelectionManifest`, `Event` and `PredictionStore`.
  No remote PR changes, pushes or new PRs.
- Pinned external CaloEmbed `e4eeb293a71e35a403884183c32b0d2e194581d4` invoked
  directly; no implementation copied into this repository and no upstream source
  edits. A version-specific in-memory constructor adapter targets CLUEstering
  2.14.0, omitting its removed `ppbin` and `block_size` arguments.
- Schema/association checks, file hashes, frozen full-LC selection, unchanged
  upstream scoring/table writer, replay records, sparse fraction/CP sidecars,
  event displays, config and reproducibility manifest. Exact same-event direct
  upstream rerun is available through `--verify-reference`.
- The committed raw `ratio_min` point is used; this differs from the older raw
  point quoted in parts of PR #2. Metric pooling follows the actual source,
  especially signed-PDG event rows for the number ratio. Fraction-aware scoring
  is documented separately; no noise/pileup fake rate is reported.

## Independently checked by executable tests

Executed in an isolated Python 3.11.14 environment on this arm64 Mac, using
CLUEstering 2.14.0 and its CPU serial backend. The build used local Boost 1.86,
Clang 19 and Conda libc++; no upstream source was patched. The native extension
files were ad-hoc signed after CMake installed their rpaths. `pip check` reports
`No broken requirements found.` The resolved Python dependencies are frozen in
`requirements.lock.txt`; native extension SHA256s are in each run manifest.

Exact final test summaries (full logs in `../local/`):

```text
baseline/tests:
21 passed, 14 warnings in 7.15s

Reused manifest, prediction/replay and hgcal_eval metric tests:
20 passed in 2.18s

External CaloEmbed tests, excluding integration tests requiring real data:
1 failed, 39 passed, 3 deselected in 1.16s
```

The 14 warnings are Matplotlib/Pyparsing deprecations. The baseline suite checks
hand-computed perfect separation, merging, fragmentation, fractional sharing,
filtering and threshold boundaries; missing/inconsistent identities;
constructor/run API compatibility; CLI output; and an all-outlier event. The
external physics suite's 16 tests all pass. The sole upstream failure is
described below, not hidden or patched.

The four-event, 48-LC **SYNTHETIC** experiment has been executed end to end. It
produces 7 reco objects, 7 CP rows and 7 signed-PDG event rows. Its expected
correctness values are pooled purity `6/7`, pooled efficiency `6/7`, and mean
signed-PDG-row number ratio `1.0`. An event-only ratio average would instead be
`1.125`, which the integration test explicitly distinguishes. These values are
fixture expectations, not scientific performance measurements.

The example is saved at `../local/synthetic-baseline/`:

- `summary.json`, three metric Parquets, `files.json`, `selection.jsonl`,
  `config.yaml`, and `reproducibility.json`.
- Existing-format `predictions/` replay shards and four `truth/*.npz` files
  retaining full sparse fractions and CP metadata.
- `event_00000.png` (separated showers) and `event_00003.png` (60/40 sharing).
  The display was visually inspected; all positions remain in original cm.
- `reference_comparison.json`: all per-LC labels and all three metric tables
  agree exactly with a second direct upstream run on the same frozen events;
  measured runtime is excluded from equality checks.

Run it again into a fresh directory with:

```bash
.venv/bin/python run_baseline.py --data local/synthetic-input \
  --output local/synthetic-repeat --synthetic --max-events 4 --verify-reference
```

Full logs are `../local/baseline-tests.txt`, `../local/existing-tests.txt`,
`../local/upstream-tests.txt`, `../local/synthetic-baseline.log` and
`../local/clue-build.log`; the build package URLs/versions are in
`../local/build-environment-osx-arm64.txt`.

Hand-computed tests use synthetic inputs only. Direct CaloEmbed agreement
checks instrumentation, not independent detector physics or Max's historical
environment. No claim of real-data reproduction or supervisor/student
verification is made.

## Blocked

No compatible real HGCAL HDF5 file was found in the checked project locations:
`Documents`, `Downloads` (initial bounded search), the HGCAL OneDrive project,
`DEVIN_PRESERVATION`, and `hpc_home/HGCAL`. The latter mirror contains placeholder
directories rather than a mounted remote dataset. `/vols/cms/mm1221` is absent
on this Mac. No production data were copied and no remote data access was
attempted.

To unblock the scientific experiment, provide access to an approved directory
with the documented CaloEmbed HDF5 schema, plus its production provenance
(CMSSW release/configuration, geometry, generator, pileup, and sample identity).
Then run the real-data command in README. Its direct upstream comparison uses
exactly the selected events; no comparison to the 99,700-event published average
is accepted as reproduction evidence. Historical CLUEstering version/behaviour
and reproduction of Max's real-data results remain unverified.

One upstream test failure is already independently observed at the pinned
checkout: `test_hdf5_roundtrip_offsets` imports `read_event` from
`caloembed.data.preprocess`, where it does not exist. The upstream code/test is
left untouched. Our own input-to-output HDF5 integration test covers the adapter
contract instead.
