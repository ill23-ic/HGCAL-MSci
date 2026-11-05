# Questions for Benedikt / Max (prioritised)

Back to [reset](HGCAL_RESEARCH_RESET.md). **A** = needs a supervisor decision; **B** = answerable from code but needs confirmation; **C** = answered from code (listed so the meeting does not spend time on it).

## Decisions (A)
1. **Reference baseline.** Is "HLT CLUE3D tracksters as dumped" (`ticlDumper/hltTiclTrackstersCLUE3DHigh`) plus Max's tuned raw-coordinate CLUEstering the agreed reference pair, or do you want offline CLUE3D from a specific CMSSW release?
2. **Data.** May Isaac use Max's HDF5 (`/vols/cms/mm1221/cms/Data/{d5,d7,d10}`)? From RCS or only the HEP cluster? Which CMSSW release/config produced the ROOT files, and is there PU?
3. **Relationship to CaloEmbed.** Extend it (contribute upstream), benchmark it independently, or both? May we cite its committed results? May we receive `geo_transformer_a6000_500k/best.pt`?
4. **Mandatory validation.** Which plots/metrics are required (purity/efficiency/number ratio as in `physics.py`? energy response? CMS-associator scores?), and which note defines the thresholds (0.2 / 0.5)?
5. **Integration target.** TICL v5 as experimental reference and v6 (`feature/ticlv6-cluestering-wip`, `HGCalCLUEsteringTrackstersProducer`) as integration target? Which branch should the interface note be written against?
6. **Shared layer clusters.** The HDF5 keeps per-LC CaloParticle energy fractions (`coo_fraction` = 1/multiplicity), but `physics.py` scores with the argmax CP and the full LC energy. Should the reference metrics be argmax (Max-compatible), fraction-weighted (closer to CMS associators), or both? Is a re-dump needed for hit-level information or the `associations` tree?
7. **Latent dimension.** Is 3-D a requirement (CMSSW-side CLUEstering cost, interpretability) or may 2/4-D be studied?
8. **Contribution.** Is "independent stratified validation + explanation of the purity loss + one controlled coupling experiment" an acceptable MSci contribution? What would not be?
9. **Roles.** Who owns data production, baseline, validation code, ML between Isaac, Louis and Max? Louis's repo reads the simplified JSONL; should both move to the HDF5 together?

## Confirmations (B)
10. The transformer dataframes (2026-08-02) were produced before the stratified raw re-tune; is there a newer front or a d10 transformer run? Why is `rhoc` at its lower bound in both transformer tunes?
11. `CLUEstering` version used for the committed results (fork `35c6096` / pyproject 2.11.0 vs PyPI 2.14.0 API change)?
12. The `geant4sim` reference net ported in `training/src/models/edgeconv.py` — private? relevant?
13. Are the `closeby_layer_clusters` JSONL files derived from the same production (and how), so our earlier numbers can be contextualised?

## Already answered from code (C)
- Truth fraction in the HDF5 = 1/`vertices_multiplicity` = the CaloParticle's energy fraction of the LC (CMSSW `SimTrackstersProducer`; CaloEmbed `tests/test_preprocessing.py`). LCs with no CP energy are dropped (~0.003%, `preprocess.py` l.92).
- Max's learned pipeline: 6-layer geometry-bias transformer, 3-D output, margin loss δ_v 0.5 / δ_d 1.5, 450k training events; CLUEstering euclidean; d5 results purity 0.886 / eff 0.960 / ratio 1.14 vs raw 0.947 / 0.952 / 2.17 vs CLUE3D 0.850 / 0.950 / 4.16.
- CLUE parameter definitions and tuning protocol: `docs/raw-clue-baseline.md`, `tune_clue.py`, `eval_front.py` (file-disjoint validation).
- TICLv6 branch contents and commit hashes: [MAX_REPOSITORY_AUDIT.md §G](MAX_REPOSITORY_AUDIT.md).
