# Devin session notes — hgcal_lab v3 review, hardening and git setup (2026-11-05)

Scope: reviewed `hgcal_lab_v3` (the independent LC grouping lab + `hgcal_eval`), hardened it for
PBS, put both it and `HGCAL-MSci` under git, and pushed `HGCAL-MSci` to GitHub
(`ill23-ic/HGCAL-MSci`, private — returns 404 unauthenticated).

## Repo state

- `HGCAL-MSci/` — live repo, tracks `origin/main` → github.com/ill23-ic/HGCAL-MSci.
- `hgcal_lab_v3/` — separate local-only repo kept as the v3 archive; all patches mirrored there.
  Can be dropped or stripped of `.git` — HGCAL-MSci is now canonical.
- `.gitignore` (HGCAL-MSci) excludes `local/`, `*.pt`, `*.jsonl.gz`, `*.tgz`, PBS `.o`/`.e` files.

## Commits on HGCAL-MSci main

```
464829d Baseline parity: per-epoch node resample (train), fixed subset (eval);
        event-level early-stop loading; group-interleaved splits; append-only history
5a727af Review fixes: --no-test dev mode, nonzero exit on failed routes, atomic results,
        preflight deps, incremental history
2ab068a Tune on ARI only, detach logging scalars, weights_only checkpoint loads
6937959 Harden run_rcs for PBS: per-route error guard, incremental results.json, split warning
a827de8 Initial commit: HGCAL-MSci project with hgcal_lab v3 and hgcal_eval
```

## What changed and why

Robustness / PBS safety
- `guarded()` wraps each route; failures recorded as `<route>_error` in `results.json`; the
  script still exits non-zero if any route failed, so PBS exit status and `afterok` deps are
  meaningful again.
- `results.json` rewritten atomically (tmp + `os.replace`) after every route — a walltime kill
  loses at most the in-flight route.
- `--run-dir` refuses non-empty directories without `--overwrite`.
- `history.jsonl` appended one line per epoch — learning curve survives a kill mid-training.
- `submit_lab.pbs` no longer `pip install`s on the compute node; it preflights
  `numpy/scipy/torch` and exits 1 if missing. `--device` is explicit (`HGCAL_DEVICE`, default
  `cuda`) — no silent CPU fallback. `HGCAL_LAB_EXTRA` passes arbitrary extra args.

Correctness / baseline parity
- Grid tuning now calls `adjusted_rand_index` directly instead of full `evaluate_event`
  (drops the wasted O(N^2) pair-mask work; identical selected thresholds).
- Node-cap behaviour now matches `ticl_gnn.py`: training resamples the cap each epoch
  (seeded per `(seed, epoch, event)`, order-independent); validation-loss and metric
  evaluation use a fixed subset per event. Previously every split was capped once at load.
- `load()` early-stops at event granularity via `read_jsonl_gz(max_events=)` and
  `split_files` round-robin interleaves sample dirs, so a small `--max-events` covers all
  samples. Split membership unchanged (manifest parity preserved).
- `--no-test` dev mode: test split not loaded, metrics reported as `val_*` — use for
  iteration; default full runs still evaluate test once.
- `torch.load(..., weights_only=True)`; logging scalars detached (warnings silenced).

## Verification performed

- 35 tests pass (27 hgcal_lab + 8 hgcal_eval), zero warnings.
- End-to-end smoke run on synthetic CLUEEEE-format data: file split correct
  (80/12/8 per sample dir), all routes produce sane output, `results.json` + checkpoints
  + `history.jsonl` written.
- g0 route metrics identical pre/post parity change (eval subsets unchanged); trained routes
  differ by design (resampled training subsets).
- Failure paths verified: empty data -> routes error, exit 1; reused run dir -> refused, exit 1.

## Still open (before the real PBS run)

1. Calibrate walltime — 6h default is unvalidated. Suggested probe:
   `HGCAL_LAB_ROUTES=g0,dec HGCAL_LAB_EPOCHS=5 HGCAL_LAB_EXTRA="--no-test --max-events 200"`.
2. On the login node: confirm `local/venv` has numpy/scipy/torch, `module avail PyTorch`
   matches `submit_lab.pbs`, and `HGCAL_DATA_DIR` exists.
3. Optimiser/resume checkpointing not implemented — v4 scope if wanted.
4. `experiments_real{,_oc,_ward}.py` are dev-box leftovers with hardcoded `/home/ubuntu`
   paths — dead code, remove or port to run_rcs when convenient.

## Review ledger (external review findings -> status)

- test set evaluated every run -> `--no-test` added; default behaviour unchanged
- all-failures still exit 0 -> fixed (exit 1 after writing results)
- non-atomic results.json, overwrite-prone dirs -> fixed
- pip install on compute node + silent CPU fallback -> fixed (preflight + explicit device)
- 6h walltime unproven -> open (calibration run needed)
- load() read-then-truncate -> fixed (true early stop)
- fixed cap at load broke baseline parity -> fixed (per-epoch resample / fixed eval subset)
- run.json lost on kill -> history.jsonl append-only (run.json still end-of-fit; acceptable)
