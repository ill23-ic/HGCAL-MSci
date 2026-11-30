# RCS: next jobs (added 2026-11-02)

Everything here lives in your own wrapper (`HGCAL-MSci`). Benedict's modules in
`local/original/` and the `CLUEEEE/` folder are untouched.

## 0. Sync this folder to RCS (from your Mac)

```
cd ~/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/HGCAL-MSci
rsync -av --exclude 'local/cache' --exclude 'local/venv' --exclude 'local/runs' --exclude '__pycache__' \
  submit.pbs local/experiments hgcal_lab hgcal_eval \
  ill23@login.cx3.hpc.imperial.ac.uk:HGCAL/HGCAL-MSci/
```

## 1. Khosla diagnosis (Benedict's code unchanged; config only)

`local/experiments/config_khosla.json` = `local/original/config.json` with
`contrastive_mode: "khosla"` and `lambda_clue: 0.0`. `submit.pbs` now forwards
`HGCAL_CONFIG` and `HGCAL_RUN_DIR` to `train.py`.

```
cd ~/HGCAL/HGCAL-MSci
qsub -N hgcal_khosla -v HGCAL_MODE=trial,HGCAL_EPOCHS=15,HGCAL_CONFIG=local/experiments/config_khosla.json,HGCAL_RUN_DIR=local/runs/khosla_15ep submit.pbs
```

When done: `tar czf ~/khosla.tgz -C local/runs khosla_15ep` and send it to Devin
(the printed ARI will stay ~0 because the script scores soft-CLUE argmax; the
real readout is hard CLUE / Ward on the saved embeddings, done offline).

## 2. Independent lab, full comparison (GPU)

`hgcal_lab/` and `hgcal_eval/` (v3) sit inside `HGCAL-MSci`, as `submit_lab.pbs` expects.

```
cd ~/HGCAL/HGCAL-MSci
qsub hgcal_lab/submit_lab.pbs                                   # 30 epochs, full events, all routes
qsub -v HGCAL_LAB_EPOCHS=10,HGCAL_LAB_MAXNODES=256 hgcal_lab/submit_lab.pbs   # quick first pass
```

Routes (env `HGCAL_LAB_ROUTES`, default `g0,dec,dec_static,attention,dec_oc`):
geometry+CLUE, DynamicEdgeConv+SupCon, static-kNN EdgeConv+SupCon, local attention+SupCon,
DynamicEdgeConv+Object Condensation; CLUE and Ward readouts tuned on validation.
Output: `local/runs/lab_<timestamp>/results.json`. Send that folder to Devin too.

## Notes

- `train.py --mode` accepts only `smoke` or `trial`; there is no "full" mode.
- Tests (CPU, seconds) run on the Mac: `conda activate astroenv && cd HGCAL-MSci && python -m pytest hgcal_lab/tests hgcal_eval/tests -q`.
- The old top-level `HGCAL/hgcal_lab` (v1) was renamed `hgcal_lab_old_v1`; `hgcal_lab_v3.tgz` is the archive that was unpacked.
