# Truth association (1/multiplicity) and dropped noise LCs: what they permit us to claim

Back to [reset](HGCAL_RESEARCH_RESET.md).

> **Correction.** Earlier versions of these documents, and my assessment message of 5 Nov, said that `1/multiplicity` meant equal sharing and was not an energy fraction. **That was wrong.** In CMSSW, `vertex_multiplicity` is written as **1/f**, where f is the CaloParticle's energy fraction of the layer cluster. Sources: `SimCalorimetry/TICLSimProducers/plugins/SimTrackstersProducer.cc` on master (l.230–235); the same formula at `RecoHGCal/TICL/plugins/SimTrackstersProducer.cc` in CMSSW_13_0_0, 14_0_0 and 15_0_0. CaloEmbed's own `preprocess.py` docstring ("energy fraction = 1/multiplicity") and `tests/test_preprocessing.py` (mult 1.5 → f 0.667; Σf ∈ (0, 1]) agree. The only contrary statement is the `margin.py` docstring ("a shared hit has p = 0.5 exactly"), which holds only for equal splits.

## 1. What the data contain (confirmed)
- `SimTrackstersProducer::addTrackster`: for each CaloParticle and each LC in its CaloParticle→LC association, `f = sharedEnergy / LC.energy()`. LCs with `f < fractionCut` are skipped (default 0). The producer stores the LC index and `multiplicity = 1/f`, and subtracts f from that LC's remaining mask. The residual `1 − Σf` goes into a separate **PU** sim trackster (`makePUTrackster`, instance `"PU"`).
- TICLDumper's `simtrackstersCP` tree reads `ticlSimTracksters:fromCPs` (`ticlDumper_cff.py`), so the PU residual trackster is not in it. `vertices_energy` is the **full** LC energy (`associated_cluster.energy()`).
- CaloEmbed `preprocess.py`:
  - `coo_*` keeps every (LC, CP, f);
  - `argmax_cp_idx` / `argmax_fraction` store the dominant CP (ties → lower index);
  - LCs not in any CP list are dropped (`n_noise_lc` recorded, ~0.003%).
- CaloEmbed `physics.py` uses only `argmax_cp_idx` and the full LC energy.
- **Unknown:** the CMSSW release that produced Max's ROOT files. The formula has been stable since at least 13_0_0, so this is very likely what the data contain, but it should be confirmed (supervisor Q2).

## 2. Claims, metric by metric

| quantity | what the current scoring permits | what it does not permit | fix available without a re-dump? |
|---|---|---|---|
| **Purity** (`s<0.2`, argmax truth, full E²) | "Fraction of reco objects whose E² is ≥ 80% on LCs dominated by the matched CP", as a relative comparison between methods on identical events | A CMS reco-to-sim score. A 60/40 LC counts 100% to its dominant CP, so objects built from shared LCs look purer (or less pure) than their true energy content. Purity across methods at different number ratios (see [comparison audit §1](MAX_COMPARISON_DEFINITIONS_AUDIT.md)) | Yes: use f·E per (LC, CP) from `coo_*` for a fraction-weighted score, and report both |
| **Efficiency** (ε ≥ 0.5) | Relative energy-containment comparison per CP on identical events | Absolute containment or energy response. The denominator counts only LCs whose argmax is the CP, so minority shares are lost and majority shares are counted in full. Not CMS sim-to-reco efficiency | Yes: denominator Σ f_ic E_i; numerator Σ f_ic E_i over LCs in matched objects |
| **Number ratio / fragmentation / merging** | Counts of ≥3-LC objects per CP on noise-free inputs | Behaviour of < 3-LC fragments (invisible); merging as a rate (needs an explicit definition, see [validation spec §3](HGCAL_VALIDATION_SPEC.md)) | Yes (definitions only) |
| **Fake rate** | Nothing about noise/PU fakes. Every input LC carries some CP energy, so a "fake" can only be a badly mixed object | Any statement about noise or pileup fakes, or robustness to noise. All methods are run on a cleaned input, which is easier than reality, and equally so for every method | No: needs the dropped LCs (re-run `preprocess.py` keeping them, from the same ROOT) and, for PU, a PU sample |
| **Energy response** | `E_R / E_S` with argmax `E_S` as a proxy | Response relative to `cp_raw_energy` or `regressed_energy` without stating the definition | Partly: `cp_raw_energy` is stored |

## 3. Practical rules for our reports
1. Every metric table labels its truth as "argmax-CP, full LC energy" or "fraction-weighted (f·E)", and never mixes the two.
2. Report the share of LCs (and of energy) with dominant f < 0.9 per stratum, so readers see how much the argmax simplification matters.
3. Say "noise-free (LCs without CaloParticle energy removed), no-PU (by directory name; unconfirmed)" next to every result.
4. "Fake rate" is reported only once noise LCs are retained.
