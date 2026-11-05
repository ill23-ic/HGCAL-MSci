# Source-level audit of Max Marriott-Clarke's repositories (and related)

Inspected 2026-11-05 by Devin from shallow clones (`main`, depth 1) and the GitHub API. Every claim is tied to a commit. "Reuse" means *with Max's permission and attribution*; none of this is our code. Back to [reset](HGCAL_RESEARCH_RESET.md).

| Repo | Commit (main) | Last push | License | Files |
|---|---|---|---|---|
| `mmarriot/CaloEmbed` | `e4eeb293a71e35a403884183c32b0d2e194581d4` | 2026-08-03 | **none** | 187 |
| `mmarriot/ReGraphCL` | `85f9583c74bbbbb5a016de67a42306a8bdcdfdd9` | 2026-05-15 | MIT | 755 |
| `mmarriot/CLUEstering` (fork) | `35c60967e44d2fe474b0dff37a69b22a9d42039e` (upstream `cms-patatrack` main `785a18d`) | – | MPL-2.0 | 332 |
| `mmarriot/cluestering_patatune` | `cad7b00a02bc58aa7af56e5c933b5408cc20834c` | – | none | 36 |
| `mmarriot/CML-` | `ab7b0433a058197f5c8993aaae297f83ed087135` | 2026-04-05 | none | 7 |
| `mmarriot/cmssw` | HEAD `8eb7d85447e0`; `feature/ticlv6-cluestering-wip` `b97d3e745d97`; `feature/ticlv6-cluestering-het-pid` `a674053e`; `feature/ticlv6-cornetto-alpaka-wip` `ce17ffde`; `cluestering_for_LCs_CMSSW_20_1_X` `0f0d26a2`; `truth-adaptive-associator-v1-cluestering` `4a62c617` | 2026-10-28 | Apache-2.0 (CMSSW) | – |
| `KingL0ui5/HGCAL` (Louis) | `d92f6452c92e07ec43f0fc2bf3d4405195e60a9f` | 2026-10-30 | none | 8 |
| `ill23-ic/HGCAL-MSci` (ours) | `2e04ac9` on PR #1 branch; `0decd35` main | 2026-11-05 | private | – |

## A. CaloEmbed (highest priority)

**Purpose (confirmed).** Learned 3-D coordinates for CLUEstering on HGCAL layer clusters, with a raw-coordinate CLUEstering baseline, a CLUE3D reference and physics metrics. `README.md` is 12 bytes; the documentation is `docs/learned-coords-for-clue.md` (design + training spec) and `docs/raw-clue-baseline.md` (baseline tuning methodology). `.claude/settings.json` is present (AI-assisted development).

**Layout (confirmed).** `caloembed/{data/{preprocess.py,loader.py}, coords/raw.py, clustering/{clue.py,agglomerative.py}, embed/{gnn.py,transformer.py}, metrics/physics.py, scripts/{preprocess_root,run_pipeline,run_clue3d_baseline,run_clue_transformer,tune_clue,tune_clue_transformer,tune_clue_gnn,eval_front,plot_metrics,plot_3d_events,...}}`, `training/{src/{data.py,loop.py,sampler.py,models/{edgeconv.py,geo_transformer.py},losses/{infonce.py,margin.py}},configs/*.yaml,tests/}`, `configs/*.yaml`, `condor/*.sub` (Imperial HEP HTCondor, `/vols/cms/mm1221`), `results/`, `plots/`. Note: `coords/embed.py` named in doc §9 does **not** exist; the learned path is `scripts/run_clue_transformer.py` + `embed/transformer.py`.

**Data format (confirmed, `data/preprocess.py`).** Input TTree `ticlDumper/simtrackstersCP`; per event `n_cp = NTracksters`, `n_lc = NClusters`; LC x/y/z/E are taken from the sim-trackster `vertices_*` arrays; truth `argmax_cp_idx` = CP with the highest fraction, where **fraction = 1/vertices_multiplicity** (= the CaloParticle's energy fraction of that LC, by CMSSW construction; ties → lower CP index; corrected 2026-11-05); sparse `coo_{lc_idx,cp_idx,fraction}` kept; LCs covered by no CP are dropped ("noise", quoted ~0.003%) and a compact index is written; `event/{n_lc,n_cp,n_noise_lc,cp_raw_energy,cp_pdg_id}`. HDF5 groups `lc/`, `truth/`, `event/`. Layer id, n_hits and time exist in the TICLDumper `clusters` tree (`cluster_layer_id`, `cluster_number_of_hits`, `cluster_time`, master TICLDumper.cc) but are not exported.

**Training (confirmed).** `training/src/data.py`: features in `FEATURE_TRANSFORMS` (x/100, y/100, z/400, log1p E, eta, phi, sin/cos phi); file-level split stratified by n_cp (each HDF5 file holds one n_cp), test files recorded in `splits.json` and never loaded. Models: `edgeconv` (port of a reference contrastive net from a `geant4sim` tree we do not have: MLP → static kNN EdgeConv, out 8, k 20) and `geo_transformer` (hidden 128, 6 layers, 8 heads, out 3, pairwise geometry-bias MLP on Δ(x,y,z,eta,sinφ,cosφ), SwiGLU×2, DropPath 0.1). Losses: `infonce` (per-event supervised InfoNCE on `argmax_cp_idx`) and `margin` (`L_var` hinge δ_v=0.5 + `L_dist` hinge 2δ_d=3 + 1e-3 `L_reg`, node weight `E·(0.1+0.9·clamp((p−0.5)/0.5))`, so LCs whose dominant fraction is ≤ 0.5 get the floor weight (the `margin.py` docstring's "a hit shared between two showers has p = 0.5 exactly" holds only for equal splits)). Runs: `geo_transformer_v100_200k` (180,100/19,900 events, 50 epochs, best val loss 0.159, 2026-07-24, git `6bcef64`) and `geo_transformer_a6000_500k` (449,900/50,100, 30 epochs, 0.162, 2026-07-26, git `a80135d`). Checkpoints are on `/vols/cms/mm1221/cms/CaloEmbed/results/training/...`, not in the repo. Tests: 43 in `tests/` (physics 16, preprocessing 17, clue3d 10) + 71 in `training/tests/`.

**Reconstruction / clustering (confirmed).** `clustering/clue.py` wraps `CLUEstering.clusterer(dc, rhoc, do, dm, ppbin)` (5 positional args; PyPI 2.14.0 takes 4 → version pin needed), `run_clue(backend, block_size, device_id)`, outliers `-1`. Raw pipeline uses metric `weighted_chebyshev` with weights `[1,1,z_scale]`; learned pipeline uses `euclidean`.

**Validation (confirmed, `metrics/physics.py`).** Reco object = CLUE cluster with ≥3 LCs. `score(R,S) = 1 − Σ_{R∩S}E² / Σ_R E²`, matched S = argmin; pure if score<0.2. Efficiency of CP j = Σ E of LCs in j that lie in reco objects matched to j, over Σ E of j; efficient if ≥0.5. Number ratio = n_reco/n_cp. All on hard `argmax_cp_idx`. `run_pipeline.py` writes `objects/efficiency/events.parquet` with `pdgid`, `n_truth_cp`, `file_name`, `event_idx`; `plot_metrics.py` filters by |pdgId| and bins by energy; **no overlap or purity stratification is implemented** (doc §8 asks for it).

**Tuning (confirmed).** `scripts/tune_clue.py`: patatune MOPSO, objectives `max_purity_score`, `min_efficiency`, `penalized_ratio` (per-event extrema), feasibility `ratio_cap`, log-space bounds; `eval_front.py` re-scores the front on a **file-disjoint** validation set (refuses the tune's `select_seed`). `docs/raw-clue-baseline.md` lists the four defects of the first raw tune and success criteria.

**Demonstrated results (confirmed from `results/dataframes/*/summary.json`; Max's numbers on Max's data; not reproduced).** d5 = `/vols/cms/mm1221/cms/Data/d5/100k_mix_sep/hdf5`, 99,700 events; d10 = 99,800 events.

| sample | pipeline | purity | efficiency | n_reco/n_sim | ms/event | notes |
|---|---|---|---|---|---|---|
| d5 | CLUE3D (HLT, from dump) | 0.850 | 0.950 | 4.16 | – | 2026-06-10 |
| d5 | raw CLUEstering `dc 1.1784 rhoc 2.258 do 3.995 dm 2.572 z 0.1` | 0.947 | 0.952 | 2.17 | 6.6 | git `37994ff` |
| d5 | raw CLUEstering ratio-min `dc 1.052 rhoc 2.223 do 7.548 dm 3.035 z 0.104` | 0.940 | 0.961 | 2.01 | 3.4 | 2026-08-03 |
| d5 | transformer(500k)+CLUE knee `dc .242 rhoc .01 do 1.177 dm 3.776` | 0.886 | 0.960 | 1.14 | 426 | rhoc at bound |
| d5 | transformer(200k)+CLUE knee `dc .098 rhoc .01 do 1.101 dm 5.0` | 0.863 | 0.966 | 1.21 | 435 | rhoc, dm at bounds |
| d5 | transformer(500k)+CLUE cap2 | 0.844 | 0.968 | 1.27 | 421 | |
| d5 | EdgeConv-InfoNCE + agglomerative | 0.686 | 0.781 | 1.31 | 26 | |
| d10 | CLUE3D | 0.929 | 0.949 | 4.22 | – | |
| d10 | raw CLUEstering (d5 point) | 0.983 | 0.953 | 2.19 | 5.7 | |
| d10 | EdgeConv + agglomerative | 0.729 | 0.855 | 1.71 | 39 | no d10 transformer run |

**Unfinished (confirmed by absence).** No stratified tables; no failure analysis of the purity loss; no d10 transformer run; transformer dataframes (2026-08-02) predate the stratified raw re-tune method; no CMSSW release/config recorded anywhere; checkpoints and data off-repo; `coords/embed.py` not implemented.

**Reuse / avoid.** Reuse the pipeline as a whole (`preprocess` → `run` → `physics` → `plot`) rather than re-implementing it; do not copy code into our repo without permission (no license); avoid re-tuning CLUE with a different objective if results must stay comparable to his fronts.

## B. CLUEstering (`cms-patatrack`, Max's fork)
C++20 density-based weighted clustering (CLUE), alpaka backends (CPU serial/OpenMP/TBB, CUDA, HIP), Python API `clusterer(density_radius, min_density, outlier_distance=None, seeding_distance=None)`, `read_data(df|array)`, `run_clue(backend=...)`, `cluster_ids`, `choose_metric`, `fit_predict`. PyPI 2.14.0 has a manylinux cp310 CPU wheel (verified: installs and clusters two 3-D blobs in 1.8 ms); GPU requires a source build (CaloEmbed documents the `nvcc` memory trap). Max's fork HEAD differs from upstream main; the fork's `pyproject` says 2.11.0. Distinct from: original CLUE (2-D per-layer), CMSSW CLUE3D (TICL pattern recognition with layer-aware, η-φ parameters), our NumPy hard CLUE, and the differentiable soft-CLUE prototype.

## C. cluestering_patatune
MOPSO tuning of 5 CLUEstering parameters (`density_radius, min_density, outlier_distance, seeding_distance, w_z`) separately for CEE (|z|<352 cm) and CHE; objectives F1 worst-case reco-to-sim score, F2 `1−min(CP efficiency)`, F3 `max(0, N−2)`; **`validate_events` asserts exactly 2 sim showers per event** and `<2` tracksters is infeasible — hard-coded to the two-particle samples (`data.py` loads `simtrackstersCP` from two ROOT files). Same `1−ΣE²/ΣE²` score as CaloEmbed. Not reusable for mixed-multiplicity data without modification; useful as a second reference implementation of the score.

## D. ReGraphCL (MSc thesis code, Max + Elizabeth Ratzer; supervision Benedikt Maier, Robert Bainbridge)
`TracksterFormation/{Mixed,elec5,pion5,elec2,pion2}/{Circle,Fraction,Full (NT-Xent, HN-NT-Xent),NT,NegativeMining,SC,Split,HyperGAT,HyperTrans}`; `TracksterLinking/`; `Validation/{TrackFormation,TrackLinking,Additional}` (notebooks + `Res{DEC,GAT,Trans}_{e,pi}.py`). Matching in `Validation/TrackFormation/ResDEC_pi.py::calculate_all_event_scores`: per (CP, trackster) pair, shared energy over shared LC ids, trackster energy, energy ratio vs regressed CP energy; thresholds applied downstream in notebooks; compared against TICL tracksters ("MT"). Model weights not in repo ("reach out"). Conda env on `/vols/cms/mm1221`. Lessons: fractional/"Split" heads were tried; hard LC sets with multiplicity are the truth representation. Not to import wholesale: experimental assumptions (2- and 5-particle samples), notebook-driven thresholds.

## E. CML- (paper sample code)
`model.py`: MLP(5→hidden) → DynamicEdgeConv (k=20) stack → 64→32→`contrastive_dim`; `CML_loss.py`: SupCon (HobbitLong form, τ=0.1); `data.py` reads a Geant4 test-beam-like tree `HGCALTBout` with `hit_x,hit_y,hit_z,hit_Edep,hit_layer` → confirms the paper's native data are standalone hits, not CMSSW layer clusters. README: the DynamicEdgeConv model is "very slow" and will not be used in CMSSW. Relevance now: historical; our earlier CML-reproduction framing is retired.

## F. hgcal_gnn
Trackster-level linking repository (previously audited; commit `3c02bf8e`). Not the LC-formation task. Retired.

## G. mmarriot/cmssw (TICLv6)
`feature/ticlv6-cluestering-wip` vs `cms-sw:master` (API compare, 2026-11-05): 115 commits ahead, 172 behind, 237 files. Contains: `Configuration/ProcessModifiers/python/ticl_v6_cff.py` ("pyTICL preset v6: Cornetto linking, hypotheses arbitrated globally, the track claim, TICL candidates built from the arbitration"); `RecoTICL/LayerClustering/plugins/alpaka/HGCalCLUEsteringLayerClustersProducer.cc`; `RecoTICL/PatternRecognition/plugins/alpaka/HGCalCLUEsteringTrackstersProducer.cc` + `HGCalCLUEsteringTrackstersAlgoWrapper`, `HGCalSoATrackstersProducer`, `HGCalTrackstersFromSoAProducer`, `PatternRecognitionbyRecovery` (LCs ≥ 50 MeV); `RecoTICL/Linking/TracksterLinkingbyCornetto`; `RecoTICL/Inference/` (ONNX: shower-shape PID, PFN, `TracksterPointCloudInferenceProducer`); `RecoTICL/Interpretation/` (arbitration MLPs); `DataFormats/{CaloRecHit/CaloClusterSoA, HGCalReco/TracksterSoA, TICL/AssociationMap}`; `SimGeneral/TruthGraphAssociatorProducers`; `Validation/HGCalValidation/HGCalValidator.cc`. Last commits 2026-10-27/28. `cluestering_for_LCs_CMSSW_20_1_X`: 9 commits (2025-11 → 2026-08-18), "HGCal: use external CLUEstering for 2D layer clustering", heterogeneous `AssociationMap`, `CaloClusterSoA`. **Interpretation:** layer clusters are moving to SoA; LC→trackster formation by CLUEstering on raw coordinates exists as an alpaka producer; a learned-coordinate stage would be a new producer feeding that wrapper's input SoA, and ONNX inference plumbing for tracksters already exists in the branch. Official `cms-sw/master`: `RecoTICL/Configuration/README.md` = pyTICL (`presets.v5()`, `hlt_presets.v5_hlt()`, offline `ticlTracksters…` vs HLT `hltTiclTracksters…`); `Validation/TICLValidation/plugins/TICLDumper.cc` present with trees `tracksters…` (per configured collection, incl. `simtrackstersCP`), `clusters`, `associations`, `candidates`, `superclustering`, `tracks`, `rechits`, `simhits`.

## H. KingL0ui5/HGCAL (Louis)
`data_louis.py`: reads our CLUEEEE-style `*.jsonl.gz` (`layer_clusters/{x,y,z,E,gen_idx}` + `genparticles`) into pandas, file-level 80/12/8 split per sample directory (same rule as our `run_rcs.split_files`). `AGENTS.md`: uv, ruff, ty, typing conventions. Interpretation: Louis is working on the same simplified sample; coordinate before either of us moves to the HDF5.

## I. ill23-ic/HGCAL-MSci (ours)
`hgcal_lab` (DEC/static-EdgeConv/local-attention encoders, SupCon/OC, NumPy hard CLUE, soft-CLUE, Ward, CML density readout), `hgcal_eval` (metrics + tests), Delivery-1 comparison foundation (PR #1: manifests, prediction stores, replay, provenance-required reports, controlled CLUEEEE config generator). 51 + 8 tests. Provenance: independently developed + agent-generated; CLUEEEE never included. What survives the reset is listed in [reset §4](HGCAL_RESEARCH_RESET.md).
