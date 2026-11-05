# First completed Imperial RCS HGCAL baseline

Recorded 30 October 2026 from terminal output supplied by Isaac. The remote run artefacts have not yet been downloaded or independently inspected.

## Completion evidence

- Overnight output file: `hgcal_15ep.o4502169`, corresponding to job sequence 4502169. The fully qualified job ID was not shown in the supplied output.
- Run directory: `/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/runs/trial_20261029T224940_726644Z`.
- Log contains epoch 15, then `Best epoch: 7`, printed validation metrics and the wrapper's `Complete. Test split untouched.` message. This confirms the runner reached its completion message after training, checkpoint reload and output generation.
- PBS accounting footer for this overnight output reports walltime **00:32:03**, CPU time **00:34:02**, CPU percent **113%** and memory **1541452 kb**. These are scheduler-reported CPU/host-memory statistics, not GPU utilisation or peak GPU memory.
- The separately queried **smoke job `4502161.pbs-7`** has `Exit_status = 0` and walltime **00:01:12**. These two lines belong to the smoke job, not the overnight run. The overnight job's PBS exit status was not queried in this paste.
- The exact GPU model, saved final `status.json`, package metadata and prediction figures remain to be inspected. The default runner requires CUDA and fails if it is absent; no CPU override appears in the supplied submission workflow.

This updates the original HPC handoff: the overnight submission and 15-epoch completion are now evidenced, and the intended smoke job succeeded. Cancellation/completion of the accidental duplicate `4502162` remains unconfirmed in the shared output.

## Validation results at the selected checkpoint

The runner selects the best checkpoint by validation loss. The following metrics are from **epoch 7**, not epoch 15. There are **1,200 validation events**; metrics are event averages on sampled layer-cluster nodes.

| Metric | Value |
| --- | ---: |
| Joint validation loss | 0.8215892096 |
| Contrastive term | 0.0190798084 |
| CLUE / pair term | 0.8025094017 |
| Noise term | 6.5580643057e-13 |
| Adjusted Rand index | 0.0007128920 |
| Pair precision | 0.3946794019 |
| Pair recall | 0.9969823314 |
| Pair F1 | 0.5517119029 |
| Noise fraction | 0.0 |
| Mean truth groups/event | 3.5 |
| Mean predicted groups/event | 1.1625 |
| Validation events | 1200 |
| Selected validation pass time | 9.536847 s |

Later displayed epochs 5–15 take approximately 120.5–120.8 seconds each for the logged training/validation iteration. This is an observed timing for this run, not a general prediction for other architectures or node counts. The six-hour request was an upper bound; the process finished much sooner.

## Interpretation

The operational milestone is achieved: the baseline can train to completion on RCS and produce checkpoint-selected validation results. The clustering result still substantially **under-segments / merges showers**.

The near-unit pair recall means most truth-positive pairs remain together, but pair precision around 0.395 means many pairs placed together are from different truth groups. The predicted group count, about 1.16 versus 3.5 truth groups, supports the same conclusion. ARI is near zero. Pair F1 around 0.55 should therefore not be presented as evidence of strong shower separation.

The displayed training loss improves while the selected clustering metrics remain poor. This alone does not establish that the encoder embeddings collapsed: the embedding geometry, soft-to-hard mapping, density weights and readout parameters can each contribute. Inspect frozen embeddings and compare readouts before assigning the cause or launching a larger model/longer run.

The configured workflow caps trial events at 256 sampled nodes and retains the supplied joint loss. Confirm these details in this run's saved `config.json`. Results are not full-event TICL reconstruction or a faithful reproduction of the CML paper's hit-level experiment. The test split remains reserved according to the wrapper log; do not open it for this diagnosis.

## Next checks

1. Retrieve the complete trial directory and corresponding PBS log. Keep both best and last checkpoints.
2. Inspect `status.json`, `environment.json`, `config.json`, `event_counts.json`, `preflight.json`, `history.json`, `used_files.json` and saved figures. Confirm completed status, GPU/device, 15 epochs, source hashes, 8,000 training / 1,200 validation events and four sample multiplicities.
3. Plot group counts and assignment quality by multiplicity and event, and inspect the saved truth/prediction examples.
4. Inspect embedding distances/neighbour consistency and compare the existing frozen embeddings with another documented readout. Keep diagnostic tuning on validation data.
5. Proceed with the separately specified DynamicEdgeConv + canonical supervised contrastive reference. Separate the encoder comparison from the CLUE readout and trainable-parameter experiments.

Do not submit another unchanged long run solely because the first completed quickly. First establish whether representation, readout or their interaction is responsible for merging.

## Retrieve results from the Mac

Run in the **Mac Terminal**, not inside the RCS SSH session:

```bash
rsync -av \
  ill23@login.cx3.hpc.imperial.ac.uk:HGCAL/HGCAL-MSci/local/runs/trial_20261029T224940_726644Z \
  "/Users/tinlokisaaclai/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/HGCAL-MSci/local/runs/"
```

To retrieve the overnight PBS log as well:

```bash
rsync -av \
  ill23@login.cx3.hpc.imperial.ac.uk:HGCAL/HGCAL-MSci/hgcal_15ep.o4502169 \
  "/Users/tinlokisaaclai/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/HGCAL-MSci/local/runs/"
```

No remote jobs or source files were modified while preparing this note.
