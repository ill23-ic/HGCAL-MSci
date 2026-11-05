# HGCAL validation specification

Back to [reset](HGCAL_RESEARCH_RESET.md). Defines what every method (raw CLUEstering, learned-coordinate CLUEstering, CLUE3D reference) is scored on, identically. Where a definition is a proxy for a CMS quantity it is named as such.

## 1. Inputs to the scorer (per event)
`labels[i]` for every evaluated LC i (−1 = outlier/unassigned), `E[i]`, `cp_of_lc[i]` (hard truth, argmax) and, when available, the sparse fractions `(i, c, f_ic)`; `E_cp[c]`, `pdg[c]`; the identity of every LC (file, event, original index) so that all methods are scored on the same LCs (our Delivery-1 `SelectionManifest` / `PredictionStore` enforce this).

## 2. Object definitions
- Reco object R: set of LCs with the same label ≥ 0 and |R| ≥ `min_lc` (CaloEmbed uses 3).
- Sim object S: CaloParticle / sim-trackster c.
- Reco energy `E_R = Σ_{i∈R} E_i`; sim LC energy `E_S = Σ_{i: cp_of_lc[i]=c} E_i` (proxy; the CMS sim energy would use fractions).

## 3. Metrics (CaloEmbed `physics.py` form, which we adopt as the primary proxy)
1. **Reco-to-sim score** `s(R,S) = 1 − Σ_{i∈R∩S} E_i² / Σ_{i∈R} E_i²`; match `S*(R) = argmin_S s`; **purity flag** `s(R,S*) < 0.2`; report mean fraction of pure objects and the score distribution. (Proxy for the CMS trackster→simTrackster score, which uses rechit energy fractions; equivalence not proven.)
2. **Sim-to-reco efficiency** `ε(S) = Σ_{i∈S, i∈∪{R: S*(R)=S}} E_i / E_S`; **efficient** if `ε ≥ 0.5`. (Proxy.)
3. **Fragmentation**: `n_reco(S) = |{R : S*(R)=S}|`; fragmentation rate = fraction of S with `n_reco ≥ 2`.
4. **Merging**: a reco object R is merged if ≥2 sim objects each contribute ≥ 20% of `Σ_{R} E_i²` (threshold to be fixed and tested); merge rate = fraction of S whose best object is merged.
5. **Fake / unmatched**: R with `s(R,S*) ≥ 0.8` or, when noise LCs are present, R dominated by unassociated LCs. (Cannot be measured on Max's HDF5 because noise LCs are dropped; state that.)
6. **Object count**: `n_reco / n_sim` per event (CaloEmbed `number_ratio`).
7. **Energy response / resolution**: `E_R / E_S*` for matched pairs; mean and 68% width in bins of `E_S`; also `E_R / E_cp,raw` where `cp_raw_energy` is available.
8. **Stratification (mandatory)**: by |pdgId| (EM 11/22 vs hadronic 211/...), by n_cp, by overlap (min raw-space distance between CP barycentres, or ΔR), by LC purity bin (`argmax_fraction` 1.0 vs <1), by CEE/CHE (|z| < 352 cm), by energy.
9. **Event displays**: x–y and z–(x or y) scatter of LCs coloured by truth, by raw-CLUE label, by learned-CLUE label, by CLUE3D label, same event, same axes; one isolated event, one overlapping, one hadronic.
10. **Cost**: ms/event for clustering and for inference, peak memory, on a named device.

Diagnostic (secondary) metrics kept from our evaluator: ARI, pair precision/recall/F1 (with the all-one-cluster control shown alongside), kNN purity.

## 4. Truth matching rules
- Hard truth = `argmax_cp_idx`; when fractions exist, report the fraction-weighted versions of (1)–(2) as a second column and never mix the two in one table.
- Ties in argmax → lower CP index (as in `preprocess.py`); record the rule.
- LCs with truth −1 are excluded from sim-side denominators but kept in reco objects (they can make an object impure); report their fraction.

## 5. Splits and tuning
- File-level split, stratified by n_cp; test files listed in a hashed manifest before any training or tuning; never opened until the final table.
- CLUE parameters tuned per coordinate system on the **validation** files only (CaloEmbed `tune_clue.py` objectives or a fixed grid), then frozen; both raw and learned get their own tuned set (otherwise the comparison favours one space).
- Report tuning-set vs validation-set objective values (CaloEmbed success criterion: within ~10%).
- Uncertainties: bootstrap over events (not pairs); training-seed variation reported separately if ≥2 seeds exist.

## 6. Acceptance criteria for a validation to count
1. Same event list and same LC indices for all methods (manifest digest printed in the table).
2. All methods scored by one code path with unit tests on hand-computable events (two showers, one shared LC; one fragmented shower; one merged pair; an all-one-cluster degenerate control).
3. Stratified tables present; the all-one-cluster control row present.
4. Provenance block: data path + file hashes, CLUEstering version and backend, parameter set, checkpoint hash and training config (for learned coordinates), code commit.
5. The CLUE3D column is labelled "HLT CLUE3D tracksters as dumped" (or whatever collection it is), not "TICL".

## 7. References to trace definitions to
CMS TICL validation: `Validation/HGCalValidation/plugins/HGCalValidator.cc` and the trackster↔simTrackster associators (`SimCalorimetry/HGCalAssociatorProducers`); CaloEmbed `metrics/physics.py` (tests `tests/test_physics.py`); `cluestering_patatune/objective.py::reco_to_sim_score`; ReGraphCL `Validation/TrackFormation/ResDEC_pi.py::calculate_all_event_scores`. Which CMS note the supervisors consider authoritative for score thresholds is an open question (see [supervisor questions](SUPERVISOR_QUESTIONS.md)).
