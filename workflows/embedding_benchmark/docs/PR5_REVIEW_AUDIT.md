# PR #5 CLUE review audit

The three failures were reproduced against `c7b021d`. The fixes apply to the active checkout. Source archives already prepared for HPC retain their original bytes.

| Finding | Change and verification |
|---|---|
| Default four-model pilot cannot import its CLUE runner | Both launchers check for a supported module after verifying the release checksum and before creating output or submitting jobs. The generated pilot uses `clue_comparison_runs.py` in current releases or `four_model_runs.py` in the November archive. Import errors from the selected module propagate. Tests cover both variants of the launcher, both module layouts, and rejection before submission when neither module is present. |
| Crossed primary seeds create a cycle | `R_root` and `R_all` use the same acyclic map of seed links. For each cycle, retain the lowest-index seed and remove its proposed outgoing link. The other proposed links lead to that seed. This preserves the intended merge of the cyclic basins as a counterfactual repair while retaining all acyclic proposals. `diag_events.csv` records `root_repair_cycles_collapsed` per event. The original CLUE partition and category assignments still come from the unmodified forest. Regression fixtures cover two- and three-seed cycles under both repair modes. |
| P0 reports false failures for exact EdgeConv or subset replays | `expected_mean_event_ari` is now the mean recomputed from stored labels on the selected events. Exact partition comparison still checks the rejection mask and label bijection. `archive_expected_mean_event_ari` and `archive_ari_match` record the independent archival gate, enabled only for the complete 1,200-event Transformer route with the known verified manifest SHA-256. A genuine mismatch produces `replay_mismatch` in `SUMMARY.json` and exits nonzero after writing the diagnostics. Tests distinguish a matching subset, equal-ARI but different partitions, and a failure of the independent archival gate. |

## Verification

- `bash -n` passed for both queue helpers. The 15 focused launcher, diagnostics and P0 tests passed using the existing astroenv interpreter.
- Verified the November archive SHA-256 (`bed0cb6708182d85041658bde51eb1bfc5f5bd2344dbfc1686b146f37ecc40e7`). Both generated pilot snippets ran with CLUEstering 2.14.0 from its temporary extraction and from the current benchmark checkout. Euclidean and weighted Chebyshev each returned `[0,0,0,1,1,1]` for the two-cloud fixture in all four runs.
- The six pinned benchmark hashes and all 13 `next_experiments.CORE` source files matched their pre-fix versions. The archived P0, P1 and P2 diagnostic sources also matched their original versions.
- A direct-native P0 fixture reproduced its stored partition and returned `match` with native and stored mean ARI both `1.0`. The full-cohort archival gate was inapplicable to that fixture.
- All 32 root tests passed with the pinned CaloEmbed checkout and resident native serial binding available, including the benchmark suite in a temporary extracted release. A separate standard-library-only build verified all 123 final payload hashes, including the audit and both new test modules.

## HPC scope

The cycle fix applies to future P0 diagnostics, P1 final reporting and P2 frozen diagnostics. P1 Stage A and the P2 `--pilot-only` path exit before the affected work. Use a newly packaged release for future affected phases. Previously submitted jobs, historical results and existing archives were left in place. This audit used synthetic events and did not submit PBS jobs or run on the physical-event cohort.
