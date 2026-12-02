# Zero-weight soft-solve bypass (C-K0 / C-P0)

**Status: lab side implemented and tested; CLUEEEE side blocked (source not available in this session).**

## Lab (`hgcal_lab/train/loop.py`)
`Config.objective == "supcon_softclue"` with `lambda_clue == 0` now skips `soft_clue` entirely unless
`Config.force_soft_solve=True` (the historical path, kept for replay). `tests/test_zero_weight_bypass.py`
checks on a deterministic fixture that loss value and encoder gradients match the old zero-weight path
and the plain `supcon` objective to float tolerance, and that no solve is executed.

## CLUEEEE (working copy only; never the original)
Spec for a patch to `local/working/ticl_gnn.py` (to be applied by Isaac to the WORKING copy after
confirming its sha256 equals `local/original/ticl_gnn.py`):
1. In the objective, guard the call that builds the soft-CLUE result with `if cfg.lambda_clue != 0:`;
   when skipped, set the CLUE/pair/noise loss parts to zero tensors of the right device/dtype.
2. Validation metrics that need `clusters` (ARI etc.) must still call `model.clue(...)` under
   `torch.no_grad()`, timed separately; evaluation cost is then reported apart from training cost.
3. Parity check before use: for one fixed event and seed, loss value and `model` gradients with the
   patched code at `lambda_clue=0` must equal the unpatched code at `lambda_clue=0` within 1e-6.
4. Record the patched file's sha256 in the run's environment.json (train.py already hashes code_dir).
Until (3) has been run on the real modules, C-K0/C-P0 runtimes are not contrastive-only benchmarks.
