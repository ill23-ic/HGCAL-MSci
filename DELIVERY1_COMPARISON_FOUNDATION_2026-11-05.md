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

```
cd hgcal_lab && python -m pytest -q tests      # 48 passed (28 pre-existing + 20 new)
cd hgcal_eval && python -m pytest -q tests     # 8 passed
```
New: `test_manifest.py` (12: stable keys across files, deterministic/label-blind selection, digest order, split verify + sha mismatch, manifest roundtrip, tamper detection, input mismatch), `test_predictions_compare.py` (10: roundtrip, sharding, identity preservation, aligned accept / different-selection reject, replay of two readouts, readout-failure recording, synthetic report, controls), `test_density_readout.py` (5), `test_clueeee_adapter.py` (4: missing source blocked, digest mismatch blocked, fixture load, npz import incl. the real `benedict_example_prediction.npz` when present), `test_zero_weight_bypass.py` (2: solve skipped, loss+gradient parity with the old path and plain SupCon to 1e-6, config generator changes only factor keys).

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
| author hit-level data + Table 1 thresholds | native CML reproduction | blocked_missing_data (LC adaptation only) |
| `hgcal_rcs_listing.tsv` | staleness check of the RCS tree vs repo HEAD | not provided |

## Known limits / honest notes
- `shared` mode in `run_rcs.py` is smoke-tested on CPU with 2 validation events only; no GPU/full-event run exists.
- Readout grids and the demo's fixed readout parameters are tuned on validation (as before); the test split stays untouched (`--no-test`).
- The density readout is implemented from the arXiv v2 text; no author code or thresholds were available to check numerics against.
- Energy metrics remain dominant-label proxies (declared in every report).
