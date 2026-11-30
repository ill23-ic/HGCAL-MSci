# Delivery 1: comparison foundation (2026-11-05)

Branch `devin/1793852301-delivery1-comparison-foundation`, built on `main` @ `0decd35`. Offline, CPU only.
Nothing was pushed, submitted to RCS, or changed in CLUEEEE/Max's code. Every number in this document
comes from a SYNTHETIC fixture or a 2-event smoke on the two real chunks held in the cloud VM; none is a result.

## What was added (all inside the existing `hgcal_lab/`)

| piece | file(s) | what it does |
|---|---|---|
| D1.1 identity + manifests | `hgcal_lab/data/manifest.py`; `data/contract.py` (`read_jsonl_gz(source=, source_sha256=)`); `data/synthetic.py` (stable keys) | event key `<rel_path>#<record_index>@run/lumi/event`, file sha256, frozen `SplitManifest`, label-blind sha256-seeded `SelectionManifest` (per-event node subset + digest), `apply_selection` keeps `original_lc_indices`; `MismatchError` on unknown/changed events or tampered manifests |
| D1.2 predictions + comparison | `hgcal_lab/eval/predictions.py`, `hgcal_lab/eval/compare.py` | sharded `PredictionStore` (full evaluated split: indices, truth, energy, labels, embeddings, digests, per-event status); `check_aligned` rejects differing events/selections; `replay()` re-reads any readout from saved embeddings; degenerate controls (all-one, singletons, all-unassigned, perfect, label-shuffle); `compare_report()` → `report.md`/`report.json` with provenance, macro metrics, event bootstrap CIs, paired Δ vs reference, declared −1 conventions |
| D1.4 paper density readout | `hgcal_lab/readout/density.py` | CML v2 kth-neighbour density β=exp(−d_k/τ), t_β/t_d centre selection, nearest-centre assignment; explicitly not hard CLUE (no ρ_c count / follower chain / outliers) |
| D1.3 registry + CLUEEEE boundary | `hgcal_lab/baselines/registry.json`, `registry.py`, `clueeee_adapter.py`; fixture `tests/fixtures/fake_clueeee/` | registry rows T0/M1/M2/M3/C0/C1/C2/L0 with status vocabulary; adapter takes an external code dir, checks sha256 against the recorded digests, loads nothing on mismatch (`BlockedError`), imports `example_*.npz` into a store. The fixture is a stand-in interface, not Benedict's code |
| D1.5 controlled configs + bypass | `experiments/make_configs.py`, `experiments/ZERO_WEIGHT_BYPASS.md`; `train/loop.py` | C-P1/C-K1/C-K0/C-P0/C-K1L generated from an EXTERNAL original `config.json` changing only the 3 factor keys; the lab's `supcon_softclue` now skips the soft solve at `lambda_clue==0` (`force_soft_solve=True` restores the historical path) |
| runner + demo | `run_rcs.py --selection {historical,shared} [--selection-manifest F]`, `demo_compare.py` | `historical` (default) is byte-for-byte the previous behaviour; `shared` writes `split_manifest.json`, `selection_val.jsonl`, and `predictions/<route>/` stores for every route |

## Tests (CPU, `/home/ubuntu/hgcal_venv`: torch 2.14.1+cpu, scipy 1.15.3, numpy 2.2.6)

Reconciled count: `main` @ `0decd35` collects **27** tests in `hgcal_lab/tests`; this branch collects **51** = 27 + **24 new**
(the first draft of this note said "48 = 28 + 20" and quoted per-file counts of 12 and 10 for the manifest and
prediction tests; those were assert groups, not pytest items. Per file, pytest items on this branch:
`test_clueeee_adapter.py` 4, `test_contract_synthetic_clue.py` 6, `test_density_readout.py` 6, `test_eval_extras.py` 2,
`test_manifest.py` 6, `test_models_losses.py` 5, `test_object_condensation.py` 4, `test_predictions_compare.py` 6,
`test_soft_clue_audit.py` 3, `test_train_smoke.py` 5, `test_ward.py` 2, `test_zero_weight_bypass.py` 2.)

Exact output (`python -m pytest tests -q -p no:cacheprovider`):
```
hgcal_lab : 51 passed, 1 warning in 3.27s
hgcal_eval:  8 passed in 0.06s
```
(the one warning is the pre-existing torch `weights_only` deprecation notice in `test_train_smoke.py`.)

New checks added after review: `compare_report` raises `ProvenanceError` for a non-synthetic trained-model store that
lacks `provenance.{checkpoint_sha256, config, code_sha256}` (geometry-only `objective_id="none"` and `SYNTHETIC`
stores are exempt; `allow_missing_provenance=True` stamps a MISSING PROVENANCE warning instead); all paired statistics
and the main metric table use ONE common mask (status ok in every store, per metric additionally finite in every store),
with `n_valid_all` / `n_common_valid` / failed-event list reported, and an all-failed store yields "0 common valid events"
rather than numbers. `run_rcs.py --selection shared` now writes that provenance (best.pt sha256, `Config.__dict__`,
sha256 over `hgcal_lab/**/*.py` + `run_rcs.py`, torch version) into every trained-route store.

## Commands

```
# synthetic end-to-end demo (~1 min CPU): manifests, training, store, 3 replays, g0 control, report
python hgcal_lab/demo_compare.py --out /tmp/hgcal_demo            # -> /tmp/hgcal_demo/report/report.md
# RCS run with frozen shared selection (same flags as before + --selection shared)
python hgcal_lab/run_rcs.py --data-dir $HOME/HGCAL/CLUEEEE/closeby_layer_clusters --run-dir local/runs/lab_shared_X \
    --routes g0,dec --epochs 30 --max-nodes 256 --no-test --selection shared
# a later run reuses the SAME selection (mismatch -> hard error, not a silent comparison)
python hgcal_lab/run_rcs.py ... --selection shared --selection-manifest local/runs/lab_shared_X/selection_val.jsonl
# compare stores from any runs
python -c "from hgcal_lab.eval.predictions import PredictionStore as P; from hgcal_lab.eval.compare import compare_report as R; \
  R({k: P.open(f'local/runs/lab_shared_X/predictions/{k}') for k in ['g0_clue','dec_clue','dec_ward']}, 'local/runs/lab_shared_X/report', \
    title='...', data_source='REAL LC val split, max_nodes 256', reference='g0_clue')"
# controlled CLUEEEE configs from the external original (never modified)
python hgcal_lab/experiments/make_configs.py --original local/original/config.json --out local/experiments/controlled
# registry (refreshes C0 from the actual module digests)
python -m hgcal_lab.baselines.registry --code-dir local/original
```
Smoke actually run here: `run_rcs.py` on the two real chunks (`n2`,`n3` chunk00; 16 events → 2 val, `--max-nodes 64 --epochs 1`) in both modes; the shared run wrote `selection_val.jsonl`, three stores, and a report with `check_aligned` passing. The synthetic demo report is attached to the session.

## Blocker ledger (what Delivery 2 needs from outside this VM)

| item | needed for | state |
|---|---|---|
| `local/original/ticl_gnn.py`, `ticl_soft_clue.py` (sha256 201f32…, e5f87d…) | real CLUEEEE adapter, native validation, C-K0 working-copy bypass + parity check | **blocked_missing_source** (adapter checks digests; fixture ≠ original) |
| `local/original/config.json`, `best.pt`, `splits.json` of `trial_20261029T224940_726644Z` | C-P1 replay on the frozen validation selection; C-K1 config generation | blocked_missing_source |
| full validation predictions of the original run (not 4 `example_*.npz`) | CLUEEEE row in the comparison report | blocked (only 4 illustrative events exist) |
| CMSSW release/commit, TICL config, LC/trackster exports with constituent associations + multiplicities, fraction-aware truth | any claim about TICL v5 | blocked_missing_release / data |
| author hit-level data (standalone Geant4 hits) | native CML reproduction | blocked_missing_data (LC adaptation only). Table 1 thresholds are NOT a blocker: transcribed from arXiv:2603.23356v2 into `readout/density.py:PAPER_TABLE1` (EM CML δ_agg 8, t_β 0.4, t_d 0.45; HAD CML 10/0.4/0.45; Mixed CML 9.5/0.4/0.45; OC 6.75/0.1/0.25, 11/0.1/0.35, 7.5/0.1/0.3), tuned by the authors on an auxiliary hit dataset and on their 16-d embedding scale, so they are recorded, not reused |
| `hgcal_rcs_listing.tsv` | staleness check of the RCS tree vs repo HEAD | not provided |

## Known limits / honest notes
- `shared` mode in `run_rcs.py` is smoke-tested on CPU with 2 validation events only; no GPU/full-event run exists.
- Readout grids and the demo's fixed readout parameters are tuned on validation (as before); the test split stays untouched (`--no-test`).
- The density readout is implemented from the arXiv v2 text and Table 1; no author code was available to check numerics against, and the published thresholds are not transferable to the lab's normalised 8-d embeddings without re-tuning on validation.
- Energy metrics remain dominant-label proxies (declared in every report).

## Next: Delivery 2 preparation (commands for Isaac; nothing submitted by Devin)

Matched-input real-LC pilot, DynamicEdgeConv vs the existing `LocalAttentionEncoder`, same frozen validation
selection, common readouts (hard CLUE + Ward on the same embeddings), test split untouched (`--no-test`):
```
cd ~/HGCAL/HGCAL-MSci   # after updating the checkout to this branch
# 1) build the frozen selection with the first run; g0 is the geometry control
qsub -N lab_pilot_dec -l walltime=04:00:00 -v HGCAL_LAB_ROUTES=g0,HGCAL_LAB_EPOCHS=30,HGCAL_LAB_MAXNODES=256,HGCAL_LAB_EXTRA="--no-test --selection shared --routes g0,dec" hgcal_lab/submit_lab.pbs
# 2) attention on the SAME selection (fails loudly if the selection does not match)
qsub -N lab_pilot_att -l walltime=04:00:00 -v HGCAL_LAB_ROUTES=attention,HGCAL_LAB_EPOCHS=30,HGCAL_LAB_MAXNODES=256,HGCAL_LAB_EXTRA="--no-test --selection shared --selection-manifest local/runs/lab_pilot_dec/selection_val.jsonl" hgcal_lab/submit_lab.pbs
# 3) one report over both runs' stores (provenance is required and present)
python -c "from hgcal_lab.eval.predictions import PredictionStore as P; from hgcal_lab.eval.compare import compare_report as R; \
  S={k:P.open(f'local/runs/lab_pilot_dec/predictions/{k}') for k in ['g0_clue','dec_clue','dec_ward']}; \
  S.update({k:P.open(f'local/runs/lab_pilot_att/predictions/{k}') for k in ['attention_clue','attention_ward']}); \
  R(S,'local/runs/pilot_report',title='Pilot: dec vs attention, common readouts, frozen val selection (256 nodes)',data_source='REAL LC val split (closeby_layer_clusters), max_nodes 256',reference='g0_clue')"
```
Check `submit_lab.pbs` passes `HGCAL_LAB_EXTRA` through unchanged and that `HGCAL_LAB_ROUTES` does not override the
`--routes` inside EXTRA (if it does, pass routes only via the variable and drop `--routes` from EXTRA). Walltime is a guess:
the historical 256-node CLUEEEE run took ~32 min on an L40S for 15 epochs; no lab GPU timing exists yet.

Controlled CLUEEEE configurations (config files only; Benedict's modules untouched):
```
python hgcal_lab/experiments/make_configs.py --original local/original/config.json --out local/experiments/controlled
# C-K1 is the missing single-factor cell: khosla + lambda_clue 1.0; the existing config_khosla.json equals C-K0
qsub -N hgcal_CK1 -v HGCAL_MODE=trial,HGCAL_EPOCHS=15,HGCAL_CONFIG=local/experiments/controlled/config_C-K1.json,HGCAL_RUN_DIR=local/runs/C-K1 submit.pbs
```
Original-code validation (adapter against the real `ticl_gnn.py`/`ticl_soft_clue.py`, C-P1 replay, zero-weight parity)
stays **blocked** until it can run against Isaac's local copies; `python -m hgcal_lab.baselines.registry --code-dir local/original`
flips C0 to `available` only when the digests match.
