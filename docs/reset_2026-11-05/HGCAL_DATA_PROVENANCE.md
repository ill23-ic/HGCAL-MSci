# HGCAL data provenance: CMSSW → ROOT → HDF5 → tensors

Back to [reset](HGCAL_RESEARCH_RESET.md). Status labels: confirmed / interpretation / unknown.

## 1. The realistic pipeline (Max's CaloEmbed)

```
[UNKNOWN] CMSSW release, era/geometry, generator (pi±/e±, 2–10 particles, E 10–300 GeV inferred from dir name 1M_2_10_pi_e_d7p5_E10_300), PU: unknown
   │  cmsRun with TICL + Validation/TICLValidation ticlDumper (HLT-labelled collections: hltTiclTrackstersCLUE3DHigh)
   ▼
ROOT: ticlDumper/simtrackstersCP (truth), ticlDumper/hltTiclTrackstersCLUE3DHigh (CLUE3D reference), ticlDumper/clusters, associations, ... [confirmed branch names from TICLDumper.cc and preprocess.py]
   │  caloembed/scripts/preprocess_root.py → caloembed/data/preprocess.py  (PyROOT, per file)
   ▼
HDF5 (one file ≈ 100 events at one n_cp):
  lc/x,y,z,energy,eta,phi (float32, concatenated), lc/offsets
  truth/argmax_cp_idx (int32, local CP index), truth/argmax_fraction (= 1/multiplicity), truth/coo_lc_idx, coo_cp_idx, coo_fraction, coo_offsets
  event/n_lc, n_cp, n_noise_lc, cp_raw_energy, cp_pdg_id, cp_offsets
   │  training/src/data.py (whole files → tensors; FEATURE_TRANSFORMS; one PyG Data per event with x, y=argmax_cp_idx, frac, energy)
   ▼
tensors → model → ℝ³ coords  ──► CLUEstering(coords, weight=energy) ──► labels[original compact LC index] ──► metrics/physics.py
```
Paths (not accessible to us; Imperial HEP cluster): `/vols/cms/mm1221/cms/Data/d5/100k_mix_sep/hdf5/` (evaluation, 997 files), `/vols/cms/mm1221/cms/Data/d5/100k_mix/hdf5` (tuning), `/vols/cms/mm1221/cms/Data/d7/1M_2_10_pi_e_d7p5_E10_300/hdf5/` (training, ≥5000 files), `d10/` (evaluation, 998 files). "d5/d7/d10" is unexplained in the repo (interpretation: a separation/distance parameter, cf. `d7p5`).

## 2. Definitions
- **Layer cluster (LC):** a CMSSW `reco::CaloCluster` made per HGCAL layer from rechits by CLUE (2-D); in the dump: position, energy, layer id, number of hits, time, seed DetId, type. In Max's HDF5 only x, y, z, energy (+ derived eta/phi) survive.
- **Truth object:** a `simtrackstersCP` entry (`ticlSimTracksters:fromCPs`), i.e. the CaloParticle's sim-trackster: LC indices (`vertices_indexes`), `vertices_energy` (= full LC energy, `cluster.energy()`), and `vertices_multiplicity = 1/f` with f = (LC energy attributed to this CaloParticle by the CaloParticle→LC association) / (LC energy) (CMSSW `SimTrackstersProducer::addTrackster`; `fractionCut` default 0); plus `raw_energy`, `regressed_energy`, `pdgID`, `barycenter_*`.
- **Association in the HDF5:** `coo_{lc_idx,cp_idx,fraction}` keeps every (LC, CP, f); `argmax_cp_idx`/`argmax_fraction` are the dominant CP and its f. Σ_c f ≤ 1 per LC; the residual (energy from particles outside the CP list) goes to a separate `PU` sim trackster that is not in `simtrackstersCP`. These are the CMSSW LC-level energy fractions. CaloEmbed's `physics.py` uses only the argmax and the full LC energy. *(Corrected 2026-11-05: an earlier version of this document said the fraction was equal 1/multiplicity sharing rather than an energy fraction. That was wrong; see [TRUTH_ASSOCIATION_REVIEW.md](TRUTH_ASSOCIATION_REVIEW.md).)*
- **Noise:** LCs with no CaloParticle energy at all are **dropped** at preprocessing (`n_noise_lc` recorded, quoted ~0.003%; tuning dirs are named `raw_noPU_*`, which suggests no pileup). Consequence: objects made purely of such LCs cannot form, so a noise/PU fake rate cannot be measured from this HDF5. Partial non-CP energy inside kept LCs (Σf < 1) is still visible in `coo_fraction` but unused by `physics.py`.
- **Reco objects for scoring:** CLUE clusters with ≥3 LCs; outliers `-1` are ignored.

## 3. Our current sample (`closeby_layer_clusters/*.jsonl.gz`)
Per record: `run, luminosityBlock, event`, `layer_clusters/{x,y,z,E,gen_idx}`, `genparticles/{energy,eta,mass,pdgId,phi,pt,status,vx,vy,vz}`. Provenance: supplied with CLUEEEE; supervisor-reported as a simplified sample derived from Max's data/work (unverified). Missing: layer, n_hits, time, any fractional or multiplicity information, CLUE3D tracksters, noise/PU LCs, CMSSW release. Gate 1 cannot be passed with it. It remains useful for pipeline checks and for Louis's and our code tests, never for physics claims.

## 4. Minimal data validation contract (to implement as checks on whichever dataset we get)
| check | HDF5 (Max) | JSONL (ours) |
|---|---|---|
| event boundaries | `lc/offsets`, `cp_offsets`, `coo_offsets` monotone, last = array length | one record = one event |
| finite features | x,y,z,E finite; |z| in HGCAL range (≈320–520 cm), eta sign consistent with z | same |
| energy | E > 0 (LC), `cp_raw_energy` > 0 | E > 0 |
| unique LC indices | compact index 0..n_lc−1 unique per event; `coo_lc_idx` < n_lc | implicit (arrays) |
| association consistency | Σ over CPs of `coo_fraction` per LC ≤ 1 (< 1 when part of the LC energy comes from particles outside the CP list); `argmax_cp_idx` ∈ [0,n_cp) | `gen_idx` ∈ {−1} ∪ [0, n_gen) |
| truth-label ranges | `cp_pdg_id` ∈ expected set (±11, ±211, ...) | `pdgId` likewise |
| no split leakage | file-level split; test file list written and hashed before training (our `SplitManifest` does this) | same (our `split_files` + manifest) |
| detector-region coverage | counts per (z sign, CEE/CHE by |z|<352 cm), per n_cp file | per sample dir |
| noise accounting | `n_noise_lc` per event reported | none available |

## 5. Access and permissions (unknown until asked)
1. Can Isaac read `/vols/cms/mm1221/...` from Imperial RCS (cx3) or only from the HEP `lx` cluster? (CaloEmbed's condor files assume the HEP cluster.)
2. May we run CaloEmbed (no license) and cite its results? May we receive `best.pt` for `geo_transformer_a6000_500k`?
3. The CMSSW release, configuration and generator fragment used for the ROOT files (for the thesis and for any re-dump that adds layer/n_hits/time and the `associations` tree).
4. Whether a smaller, explicitly licensed sample (e.g. 100 files of d5) can be copied to RCS.
If (1)–(4) are refused, the request list is exactly the items above plus: a dump recipe (`ticlDumper_cff` with `simtrackstersCP`, `hltTiclTrackstersCLUE3DHigh`/offline equivalent, `clusters`, `associations`) so the data can be regenerated under supervision.
