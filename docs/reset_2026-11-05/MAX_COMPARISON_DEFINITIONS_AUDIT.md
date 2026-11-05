# What Max's committed learned / raw / HLT CLUE3D numbers mean

Scope: the `results/dataframes/{d5,d10}/*/summary.json` files in `mmarriot/CaloEmbed` @ `e4eeb29`, and the code that wrote them (`caloembed/scripts/{run_pipeline,run_clue_transformer,run_clue3d_baseline}.py`, `caloembed/metrics/physics.py`, `results/param_tuning/*/config.json`, `configs/*.yaml`). These are **Max's numbers on Max's data**. We have not reproduced them. Back to [reset](HGCAL_RESEARCH_RESET.md).

## 1. Column definitions (confirmed in code)

| summary key | definition | unit of averaging | better |
|---|---|---|---|
| `mean_purity` | fraction of reco objects with `is_pure`, i.e. reco-to-sim score `s = 1 − Σ_{R∩S*}E² / Σ_R E² < 0.2`. A reco object is a cluster with ≥ `min_lc` = 3 LCs. S* = CP minimising s. Truth = argmax CP per LC; E = full LC energy. | **pooled over all reco objects** in all events (`df_objects["is_pure"].mean()`) | higher |
| `mean_efficiency` | fraction of CaloParticles with `is_efficient`, i.e. ε ≥ 0.5. ε = (energy of the CP's argmax LCs that lie in **any** reco object matched to that CP) / (energy of all its argmax LCs) | pooled over all CPs | higher |
| `mean_number_ratio` | mean of `n_reco/n_sim` over (event, pdgId) rows. `n_reco` = reco objects whose best match has that pdgId | per (event, particle-type) row | **closest to 1**. >1 means fragmentation; <1 means merging or unmatched |
| `mean_clue_ms` (raw) | CLUEstering wall time only | per event | lower |
| `mean_ms` (transformer) | `embedder.embed(event)` + CLUEstering wall time (`run_clue_transformer.py` l.88–103) | per event | lower; **not comparable** to `mean_clue_ms` |
| CLUE3D | no timing (tracksters read from the dump) | – | – |

Consequences of these definitions:
- **Efficiency is blind to fragmentation**, because energy in all fragments matched to the CP is summed. Only the number ratio shows fragmentation.
- **Purity rewards fragmentation.** Many small objects are each more likely to be pure, and pooling over objects gives a fragmenting method more votes. A method with ratio ≈ 2–4 and a method with ratio ≈ 1.1 cannot be compared on purity at face value.
- Objects with < 3 LCs and outliers (−1) are invisible to all three metrics. Their energy counts against efficiency only.

## 2. Datasets
- **Evaluation:** d5 = `/vols/cms/mm1221/cms/Data/d5/100k_mix_sep/hdf5` (997 files, 99,700 events; same counts in all d5 summaries); d10 = `.../d10/100k_mix_sep` (99,800 events). The meaning of "d5/d10" and "sep" is not documented in the repo. Interpretation: a particle-separation parameter. **Unknown.**
- **CLUE tuning:** `d5/100k_mix` (all tunes).
- **Transformer training:** `d7/1M_2_10_pi_e_d7p5_E10_300` (a different sample: by name π/e, 2–10 particles, 10–300 GeV). Split 90/10 by file; no test fraction. So the d5 transformer numbers measure **transfer to a different sample**.
- No-pileup is suggested only by the tune directory name `raw_noPU_*`.

## 3. Tuning and test separation (confirmed)
| row | how its CLUE point was chosen | events | held-out check |
|---|---|---|---|
| raw `cluestering` (dc 1.1784…) | first MOPSO tune `raw_noPU_d5_10k`: 40×60, first 5,000 events of `100k_mix` | 5,000 (biased to low n_cp, per `docs/raw-clue-baseline.md`) | none |
| raw `cluestering_ratio_min` | pooled 3-seed stratified tune `raw_d5_strat_hx3_pooled` (4,600 events weighted to n_cp 5–7, log bounds, ratio cap 10) | 4,600 | `eval_front.py` re-scores on file-disjoint validation from `100k_mix` |
| transformer `*_knee` / `*_cap2` | `transformer_clue_d5` / `transformer_clue_500k_d5`: 40×45, first 5,000 events of `100k_mix`, euclidean, bounds dc∈[0.001,2], rhoc∈[0.01,20], do,dm∈[0.001,5]. Point picked from the front: knee = max curvature of the ratio/purity envelope; cap2 = lowest max-purity score with penalised ratio ≤ 2 (`configs/plots.yaml`) | 5,000 (same unstratified selection as the flawed first raw tune) | none recorded |
| HLT CLUE3D | not tuned; HLT `hltTiclTrackstersCLUE3DHigh` as dumped | – | – |

Whether `100k_mix` (tuning) and `100k_mix_sep` (evaluation) are statistically independent productions is **not documented**. If they are, evaluation is on events never used for tuning, which is good, but this needs confirmation.

## 4. Comparability caveats
1. **Unequal tuning protocols.** The raw ratio-min point used stratified events, 3 seeds, 60 iterations and a validation re-score. The transformer points used the first 5,000 events, 1 seed and 45 iterations, with `rhoc` at its lower bound 0.01 in both, and `dm` at its upper bound 5.0 in one. Max's own success criteria (no bound-pinned parameters) are not met for the transformer rows.
2. **Different distance metrics.** Raw uses `weighted_chebyshev [1, 1, z_scale≈0.1]`; learned uses `euclidean` in ℝ³.
3. **Single working points from a Pareto front.** The rows sit at different number ratios, so the purity difference is partly a choice of operating point. A fair statement compares fronts, or compares at matched ratio.
4. **No uncertainties.** These are single training seeds and single tunes with no bootstrap. With ~10⁵ events the statistical error is small; the systematic error from the tuning protocol is not.
5. **CLUE3D column.** These are HLT tracksters, untuned for this sample. LCs in no trackster are set to −1, the ≥3-LC filter is applied, and if a LC belongs to several tracksters the last one wins (`build_cluster_ids`).
6. **Truth and energy.** Scoring uses the argmax CP and full LC energy. This is a proxy, not the CMS associator score (see [TRUTH_ASSOCIATION_REVIEW.md](TRUTH_ASSOCIATION_REVIEW.md)).
7. **Timing.** Raw is CLUE-only; transformer is embedding + CLUE; CLUE3D has no timing. The embedder's device is not recorded in the summary.
8. **Coverage gaps.** There is no d10 transformer row, and no committed breakdown by particle type, overlap or LC purity (plots by |pdgId| and energy exist as PDFs).

## 5. What can and cannot be said
**Can say:** "In CaloEmbed's committed d5 summaries, at the working points Max selected, transformer+CLUEstering produced about 1.1–1.3 reco objects per CaloParticle, versus 2.0–2.2 for raw-coordinate CLUEstering and 4.2 for the dumped HLT CLUE3D tracksters. The fraction of CaloParticles with ε ≥ 0.5 was similar (0.960–0.968 vs 0.952–0.961 vs 0.950). The fraction of pure objects was lower (0.844–0.886 vs 0.940–0.947 vs 0.850). These are single-run, single-working-point numbers with method-dependent tuning protocols and proxy metrics."

**Cannot say:** that the learned space "beats" raw CLUEstering or CLUE3D; that the purity loss is real rather than an artefact of operating point or pooling; that any of this holds on another sample, with PU, or with CMS associator scores; or that we reproduced it.

**Smallest check that would settle the main ambiguity:** re-score raw and learned at **matched number ratio**, per event, with event bootstrap and the fraction-weighted score alongside the argmax score. This can be done from Max's `objects/efficiency/events.parquet` files if he shares them; it needs no new training.
