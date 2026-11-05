# Decision brief for Benedikt / Max: baseline, data, CaloEmbed, shared LCs

*One page. Prepared by Devin for Isaac, 5 Nov 2026. Source detail: [audit](MAX_REPOSITORY_AUDIT.md), [comparison definitions](MAX_COMPARISON_DEFINITIONS_AUDIT.md), [truth review](TRUTH_ASSOCIATION_REVIEW.md).*

**Goal of the next step:** one small, correct, reproducible physics result. Raw-coordinate CLUEstering on real HGCAL layer clusters, scored with physics metrics, with one explained failure case. This comes before any further ML.

## Already established (from public code; no permission needed to read)
- Max's CaloEmbed (`e4eeb29`) implements the full chain: TICLDumper ROOT → HDF5 → CLUEstering (raw or learned ℝ³ coordinates) → purity/efficiency/number ratio. It has 114 unit tests.
- Truth in his HDF5 is the CaloParticle sim-trackster with **per-LC energy fractions** (CMSSW stores multiplicity = 1/f). His scorer uses the dominant CaloParticle and full LC energy. LCs with no CaloParticle energy are dropped.
- His committed d5 summaries, at his chosen working points:

  | method | number ratio | efficient CPs | pure objects |
  |---|---|---|---|
  | raw CLUEstering | 2.0–2.2 | 0.95–0.96 | 0.94–0.95 |
  | transformer + CLUEstering | 1.1–1.3 | 0.96–0.97 | 0.84–0.89 |
  | HLT CLUE3D | 4.2 | 0.95 | 0.85 |

  The tuning protocols differ between methods, and there are no uncertainties.
- CLUEstering 2.14.0 installs from PyPI and runs on CPU. Max's wrapper expects the older 5-argument API, so the version must be pinned.

## Decisions needed
| # | question | proposed answer (for you to confirm or change) | unblocks |
|---|---|---|---|
| **Q1** | Which reference baseline? | Max's raw-coordinate CLUEstering at his validated `ratio_min` point, re-scored by us, **plus** the dumped HLT CLUE3D tracksters, labelled exactly so. Offline CLUE3D only if you name a release and config. | the baseline table |
| **Q2** | Which dataset, and how do we get it? | Max's d5 `100k_mix` (tuning) / `100k_mix_sep` (evaluation) HDF5. First a subset of about 50 evaluation files plus 5 matching ROOT files (for the CLUE3D column), copied to RCS or read on the HEP cluster. Also the CMSSW release/config/generator fragment, whether there is PU, and what "d5", "d10" and "sep" mean. | Gate 1 |
| **Q3** | Extend CaloEmbed or benchmark it independently? | Run CaloEmbed **unmodified** for the baseline, citing it as Max's. Keep our additions in our repo: fraction-weighted and stratified scoring, event displays, matched-ratio comparison. Ask whether his `geo_transformer_a6000_500k/best.pt` and the dataframes can be shared later. | the reproduction, without duplicating his work |
| **Q6** | How should shared LCs be scored? | Report **both**: argmax/full-E (Max-compatible) and fraction-weighted f·E from `coo_fraction` (closer to CMS). No re-dump is needed for this. A re-dump keeping noise LCs is needed only if fake rate is required. | the validation spec |

## Shortest route once Q1–Q3 are answered (CPU only, about one week)
1. Clone CaloEmbed at `e4eeb29` on RCS, pin CLUEstering, and run its tests.
2. Freeze the file list and hashes. Run `caloembed-run` on the subset at the `ratio_min` point (about 3 ms/event of CLUE), then compare to Max's summary on the same files.
3. Add the CLUE3D column (`caloembed-clue3d`) from the matching ROOT files.
4. Our addition, with tests: fraction-weighted and argmax columns; strata by particle type, n_cp, CE-E vs CE-H, and dominant-fraction bin; event bootstrap.
5. Show three event displays (isolated, overlapping, hadronic) and explain one merge or fragmentation failure.

**Not doing until you decide:** any new architecture, any GPU training, any use of the simplified JSONL sample for physics claims.
