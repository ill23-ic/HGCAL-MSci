# Code walkthrough for the student (for the next meeting with Benedikt)

Back to [reset](HGCAL_RESEARCH_RESET.md). Read the referenced files yourself; this is a map, not a substitute. Line numbers refer to CaloEmbed `e4eeb29`.

## 1. Where an event comes from
CMSSW simulates particles (here π±/e±, several per event, 10–300 GeV by the directory name) into the HGCAL geometry, reconstructs rechits → **layer clusters** (2-D CLUE per layer) → tracksters (CLUE3D), and `ticlDumper` writes ROOT trees. `caloembed/data/preprocess.py::process_event` (l.40) walks `simtrackstersCP`: for each CaloParticle it reads the LC indices it touches (`vertices_indexes`), their coordinates/energies and `vertices_multiplicity`. Each event becomes arrays `x,y,z,energy` (one row per LC) plus truth arrays. One HDF5 file ≈ 100 events with the same number of particles.

## 2. What a layer cluster is in this data
A row with `(x, y, z, E)` in cm and GeV; `eta, phi` derived (`_eta_phi`, l.33). Layer id, number of hits and time exist in the dump (`clusters` tree) but are not exported. Truth per LC: `argmax_cp_idx` (which particle it mostly belongs to) and `argmax_fraction = 1/multiplicity` (l.16; this is the energy fraction of the LC attributed to that particle. CMSSW stores multiplicity = 1/fraction, and the sparse `coo_*` arrays keep every particle's fraction). LCs that belong to no particle are dropped (l.92–99).

## 3. What enters the model, and what never does
`training/src/data.py::FEATURE_TRANSFORMS` (l.25): x/100, y/100, z/400, log1p(E), eta, sin φ, cos φ. Energy is a *feature* here and separately the CLUE *weight* later. Truth (`y = argmax_cp_idx`, `frac`) is used only in the loss; at inference the model sees features only. Check this yourself: `training/src/loop.py` passes `data.x` to the model and `data.y/frac/energy` to the loss.

## 4. The exact loss (`training/src/losses/margin.py`)
Per event, with centres `μ_c = Σ w_i z_i / Σ w_i` over LCs of truth object c:
\[ L = \frac{1}{C}\sum_c \frac{\sum_{i\in c} w_i\,\mathrm{relu}(\|z_i-\mu_c\|-\delta_v)^2}{\sum_{i\in c} w_i} + \frac{1}{C(C-1)}\sum_{c\ne c'} \mathrm{relu}(2\delta_d-\|\mu_c-\mu_{c'}\|)^2 + 10^{-3}\frac{1}{C}\sum_c\|\mu_c\| \]
with `δ_v = 0.5`, `δ_d = 1.5`, `w_i = E_i · (0.1 + 0.9·clamp((p_i − 0.5)/0.5, 0, 1))`. Words: pull every LC of an object inside a ball of radius 0.5 around the energy-weighted centre; push centres at least 3 apart; LCs whose dominant fraction p ≤ 0.5 still pull with 10% weight so they commit to one side. Shapes: `z (n_lc, 3)`, `y (n_lc,)`, `w (n_lc,)`. Contrast with SupCon (what we used): cosine similarities on the unit sphere, no absolute distance scale, so CLUE's `dc` has no meaning there.

## 5. Why the latent space should help CLUE
CLUE needs one density scale. In detector space an EM pair needs a small scale and a hadronic shower a large one. If every object becomes a blob of radius ≈0.5 with centres ≥3 apart, then `dc ≈ 1` sees one density peak per object and a valley between objects (doc §6 table). The claim is falsifiable: learned must beat raw on physics metrics with the gain on overlapping and hadronic objects, and must not lose on isolated ones.

## 6. How CLUE produces group ids (`caloembed/clustering/clue.py` → CLUEstering)
Inputs: coordinates (3 columns) and weights (E). Standard CLUE semantics (verify the exact inequalities in the CLUEstering docs before quoting them): for each point: local density ρ_i = Σ_{j: d_ij<dc} w_j (kernel choice aside); δ_i = distance to the nearest point with higher density (searched within `do`); seeds = points with ρ ≥ `rhoc` and δ > `dm`; outliers = ρ < `rhoc` and δ > `do`; every other point follows its nearest-higher, and labels propagate from seeds down follower chains. Output `cluster_ids[i]` with −1 for outliers. Parameters: `dc`(density_radius), `rhoc`(min_density), `do`(outlier_distance), `dm`(seeding_distance). Raw pipeline uses metric `weighted_chebyshev [1,1,z_scale]`, learned uses `euclidean`.

## 7. How group ids map back to physical LCs
`cluster_ids` is indexed exactly like the input rows, which are the compact LC rows of the event (`lc/offsets`). Energies and positions are read back from `lc/*` for scoring and display; nothing is "inverted". Our Delivery-1 `PredictionStore` stores `original_lc_indices` for the same reason.

## 8. What the metrics mean (`caloembed/metrics/physics.py`)
`compute_purity` (l.6): for a CLUE cluster with ≥3 LCs, score = 1 − (Σ E² over LCs that belong to its best particle)/(Σ E² over all its LCs); pure if < 0.2. `compute_efficiency` (l.80): for each particle, energy of its LCs that sit in clusters matched to it, divided by its total LC energy; efficient if ≥ 0.5. `compute_number_ratio`: clusters per particle. These use the hard `argmax` truth, so they are proxies for CMS scores (which use hit energy fractions). Say "proxy" in the meeting.

## 9. Is the experiment controlled?
Checklist: same HDF5 files and events for raw/learned/CLUE3D; file-level split fixed before tuning; CLUE parameters tuned separately per coordinate system on validation files only; test files opened once; stratified tables; event bootstrap; provenance recorded. Where Max's committed results fall short of this (no strata, transformer tunes from before the stratified re-tune), say so neutrally.

## 10. Provenance you must be able to state
Public research code: CaloEmbed, CLUEstering, ReGraphCL, CML-, Max's cmssw branches. Supplied code: CLUEEEE (not ours, not public). Independent: `hgcal_lab`, `hgcal_eval` (written with agent assistance; say so). Agent-generated: these documents and Delivery 1. Student-verified: whatever you have run and checked yourself — keep a dated list.

## 11. Five-minute version for the meeting
See [reset §5](HGCAL_RESEARCH_RESET.md) and the assessment message of 5 Nov: objective, Max's results table, the purity-loss question, the plan (reproduce baseline → stratified validation → one controlled experiment), and the two asks (data access, baseline agreement).
