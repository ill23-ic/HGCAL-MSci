# HGCAL MSci: research reset (5 November 2026)

Status labels used in all seven documents: **confirmed** = read in source at the pinned commit; **interpretation** = our reading; **unknown** = needs Benedikt/Max. Author of these documents: Devin (agent-generated), from Isaac's reset handover and the public repositories audited in [MAX_REPOSITORY_AUDIT.md](MAX_REPOSITORY_AUDIT.md). Nothing here is a result.

Companion documents: [data provenance](HGCAL_DATA_PROVENANCE.md) · [validation spec](HGCAL_VALIDATION_SPEC.md) · [baseline plan](HGCAL_BASELINE_REPRODUCTION_PLAN.md) · [4-week plan](HGCAL_4_WEEK_RESEARCH_PLAN.md) · [student walkthrough](HGCAL_CODE_WALKTHROUGH_FOR_STUDENT.md) · [supervisor questions](SUPERVISOR_QUESTIONS.md) · [decision brief](SUPERVISOR_DECISION_BRIEF.md) · [Max comparison definitions](MAX_COMPARISON_DEFINITIONS_AUDIT.md) · [truth association review](TRUTH_ASSOCIATION_REVIEW.md).

## 1. Objective (revised)

Learn a map `f: layer clusters → ℝ^d` (d small, 3 in Max's design) such that an **established density-based clusterer (CLUEstering)** with **one parameter set** forms 3-D shower objects from the learned coordinates **more accurately, by physics metrics, than from raw detector coordinates**; cluster labels are transferred back to the original layer-cluster indices, so positions and energies are never modified. The reference is raw-coordinate CLUEstering and the CMS CLUE3D tracksters; validation is reco↔sim purity/efficiency/object-count on identical events.

Confirmed source of this framing: `mmarriot/CaloEmbed` `docs/learned-coords-for-clue.md` §1 (commit e4eeb29). The supervisor meeting (Isaac's report) states the same goal.

## 2. What we assumed before, and the correction

| Previous assumption | Corrected status | Evidence |
|---|---|---|
| CLUEEEE (supplied prototype) is the baseline to reproduce and improve | A diagnostic prototype only; supervisor-reported as generated code on a simplified derived sample. Not the reference baseline. | Isaac's handover §5; no CMSSW provenance for `closeby_layer_clusters` |
| The research question is encoder/loss choice (DEC vs attention, SupCon vs OC) | The question is whether a learned low-dimensional geometry helps **CLUE**; encoder and loss matter only through CLUE's physics output | CaloEmbed doc §1, §8 |
| Max's relevant work is `hgcal_gnn` / the CML paper | Max's relevant work is **CaloEmbed** (full learned-coords + CLUE pipeline, trained at 450k events) and his **cmssw TICLv6 branch** (CLUEstering-based LC→trackster formation inside CMSSW) | audit §A, §G |
| A transformer for this task is still to be built | Built: `geo_transformer` (6 layers, d=128, 8 heads, geometry-bias attention, 3-D output, margin loss). Checkpoints exist on `/vols/cms/mm1221` (not in repo) | `training/src/models/geo_transformer.py`, `results/training/*/summary.json` |
| SupCon + L2-normalised 8-D embeddings + hard CLUE is a sensible readout chain | L2-normalised embeddings have no absolute Euclidean scale; CLUE needs one. Max's design rejects SupCon as backbone for exactly this reason | doc §4 |
| Our NumPy hard CLUE (`g0`) is a CLUE baseline | It is neither CLUEstering nor CLUE3D; must not be labelled a baseline | our `hgcal_lab/readout/clue.py` |
| Truth labels are per-LC generator indices | In the realistic data, truth = CaloParticle sim-tracksters (`simtrackstersCP`) with a per-LC **energy fraction** f stored as `vertices_multiplicity = 1/f`; Max's HDF5 keeps all fractions (`coo_fraction`) but his scorer uses only the argmax. Our JSONL has only `gen_idx`. *(Corrected 2026-11-05: an earlier version of this document said the fraction was equal 1/multiplicity sharing rather than an energy fraction. That was wrong; see [TRUTH_ASSOCIATION_REVIEW.md](TRUTH_ASSOCIATION_REVIEW.md).)* | CMSSW `SimCalorimetry/TICLSimProducers/plugins/SimTrackstersProducer.cc` l.230–235; CaloEmbed `tests/test_preprocessing.py` |
| "CLUE3D baseline" would need CMSSW to be run | CaloEmbed reads **HLT** CLUE3D tracksters (`ticlDumper/hltTiclTrackstersCLUE3DHigh`) from the same dump; it is a reference, not a re-run | `run_clue3d_baseline.py` |
| TICL v5 is the integration target; v6 is distant | Max's `feature/ticlv6-cluestering-wip` is 115 commits ahead of master, last commit 2026-10-28, and contains `HGCalCLUEsteringTrackstersProducer` | audit §G |

## 3. Corrected architecture of the study

```
TICLDumper ROOT (CMSSW; release/config: UNKNOWN, ask Max)
   └─ caloembed/data/preprocess.py ──► HDF5 (lc/{x,y,z,energy,eta,phi,offsets}, truth/{argmax_cp_idx,argmax_fraction,coo_*}, event/{n_lc,n_cp,n_noise_lc,cp_raw_energy,cp_pdg_id})
        ├─ coords/raw.py  ──► (x,y,z) + E weights ──► CLUEstering ──► labels on original LC indices ──► metrics/physics.py
        ├─ [learned]      ──► f(LC features) ∈ ℝ³ + E weights ──► SAME CLUEstering ──► SAME metrics
        └─ run_clue3d_baseline.py: HLT CLUE3D tracksters from the dump ──► SAME metrics (reference, not re-run)
```
Decision gates (from the handover) and where each stands today: **Gate 1 data** – not satisfied (no access, provenance unknown); **Gate 2 baseline** – satisfied by Max on his data, not by us; **Gate 3 validation** – metric code exists (CaloEmbed `physics.py`, 16 tests) but is a dominant-label proxy, not a CMS associator; **Gate 4 ML** – Max's transformer run exists, with an unexplained purity loss; **Gate 5 contribution** – proposed in §5 below.

## 4. What our previous work is still good for

- `hgcal_eval` metric tests and the Delivery-1 machinery (frozen event/LC-index manifests, prediction stores with provenance, replay of readouts, common finite-event masks, bootstrap reports) are evaluator-agnostic and solve the "identical events, identical LCs, same split, no test-set tuning" requirement. Plug `physics.py`-style metrics in as a second metric family.
- The CLUEEEE reproduction (val ARI ≈ 0.0007, best epoch 7, L40S) stays as a documented diagnostic of a prototype, not as a baseline.
- Retired as research directions: more encoder/objective routes, soft-CLUE, new architectures, `g0` as "TICL-like".

## 5. Proposed contribution (interpretation; needs supervisor agreement)

1. **Independent, tested, stratified physics validation** of raw CLUEstering vs learned-coordinate CLUEstering vs CLUE3D on identical held-out events (EM vs hadronic, isolated vs overlapping, n_cp bins, LC purity bins), including the failure analysis Max's repo does not commit. His committed numbers (d5): learned coordinates cut n_reco/n_sim from 2.0–4.2 to 1.14 but lose ~6 points of purity (0.886 vs 0.947) with `rhoc` pinned at its lower bound. Explaining that is a real, scoped question.
2. **One controlled experiment** on the loss↔CLUE coupling (δ_v, δ_d vs dc, dm; or latent dimension 2/3/4), everything else fixed (data, CLUEstering version, tuning protocol with held-out files, metrics).
3. **An interface note for TICLv6** written against Max's actual branch: learned coordinates as the input SoA to `HGCalCLUEsteringTrackstersProducer`, preserving LC identities.

Not proposed: new transformer families, new losses, re-implementing CLUE, or reproducing published CML numbers.

## 6. Non-negotiables carried forward
No modification of supplied CLUEEEE or Max's code; no publication of CMS data, supplied code or checkpoints; no test-set tuning; no synthetic/smoke numbers presented as results; provenance labels (public research code / supplied code / independent / agent-generated / student-verified) on every artefact; Isaac submits jobs.
