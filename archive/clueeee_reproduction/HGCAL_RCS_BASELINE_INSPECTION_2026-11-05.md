# Inspection of downloaded RCS baseline — 5 November 2026

Run: `trial_20261029T224940_726644Z`, PBS job `4502169.pbs-7`.

The run was downloaded to:

```text
/Users/tinlokisaaclai/Library/CloudStorage/OneDrive-ImperialCollegeLondon/HGCAL/HGCAL-MSci/local/runs/trial_20261029T224940_726644Z/
```

This inspection reads the saved JSON, history, four prediction NPZ files and both figures. It does not retrain, rerun full validation or independently reload the model checkpoint. Checkpoint reload success is recorded by the original runner.

## Verified execution and provenance

- `status.json` reports complete, 15 epochs, best epoch 7, checkpoint reload passed and test not evaluated.
- `environment.json` records CUDA on an **NVIDIA L40S**, PyTorch 2.1.2, CUDA build 12.1 and Python 3.11.3.
- Event counts are 2,000 training and 300 validation events for each of n2/n3/n4/n5: **8,000 training / 1,200 validation** in total.
- Both working model-module hashes and the local runner hash match the remote run's recorded hashes.
- The run's saved split manifest matches the original snapshot.
- Config confirms 256-node maximum, 8-dimensional embedding, the supplied `provided` contrastive mode, joint CLUE loss and fixed CLUE parameters.
- The test was not opened during this inspection. This is a sampled-LC baseline, not full-event reconstruction or a CML-paper reproduction.

The earlier supplied scheduler footer reported 32 minutes 3 seconds walltime. That footer is separate evidence from the downloaded run metadata.

## Aggregate validation

Best checkpoint, epoch 7:

| Metric | Value |
| --- | ---: |
| Joint loss | 0.821589 |
| Contrastive term | 0.019080 |
| CLUE term | 0.802509 |
| ARI | 0.000713 |
| Pair precision | 0.394679 |
| Pair recall | 0.996982 |
| Pair F1 | 0.551712 |
| Mean predicted groups | 1.1625 |
| Mean truth groups | 3.5 |
| Noise fraction | 0 |

Training loss falls from 0.819630 at epoch 1 to 0.783349 at epoch 15. Validation loss fluctuates, while pair F1 stays nearly flat and ARI remains close to zero. The figures were visually inspected. Lower training loss has not translated into useful shower separation.

## Exported example diagnostics

Each saved example contains 256 sampled nodes. Original event sizes are 683, 1,220, 1,438 and 1,443 nodes respectively. These are four fixed validation examples, not a random representative sample of the complete validation set.

For known-label unordered node pairs, use negative Euclidean embedding distance as a same-shower score. The AUC below is computed from each saved example's embeddings. It is an illustrative ranking diagnostic, not object purity, reconstruction efficiency or a full-validation measurement. No thresholds were tuned.

| Sample | Truth groups | Predicted groups | Pair F1 | Distance pair AUC | Mean same-shower distance | Mean different-shower distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| n2 | 2 | 1 | 0.665031 | 0.643940 | 0.385782 | 0.512207 |
| n3 | 3 | 1 | 0.560243 | 0.605753 | 0.427605 | 0.534220 |
| n4 | 4 | 1 | 0.623017 | 0.467193 | 0.414097 | 0.389645 |
| n5 | 5 | 1 | 0.419562 | 0.557464 | 0.409591 | 0.458298 |

All four predicted partitions contain one group. Their pair F1 values exactly equal the value of the trivial all-in-one partition, calculated as `2p/(1+p)`, where `p` is the fraction of known-label pairs belonging to the same truth shower. This illustrates why a nonzero F1 alone is misleading here; it does not establish the same exact partition for every validation event.

Embedding norms are approximately one, but embeddings are not all identical: distances are nonzero. Some same-shower ranking information exists in the n2/n3 examples, weaker in n5; the n4 example ranks poorly. The four exports therefore do not support claiming either complete constant-embedding collapse or a well-separated representation spoiled solely by readout thresholds.

For these examples, membership plus noise sums differ from one by at most approximately 3.9e-6. This supports numerical probability consistency on these exports, not hard clustering accuracy or gradient correctness by itself.

## Interpretation and next experiment

The portability/execution milestone is achieved. The scientific baseline substantially merges showers and has weak embedding discrimination in the inspected examples. Both representation quality and the soft-to-hard CLUE readout need investigation.

Preserve this run as the supplied joint-loss reference. Before another unchanged long run:

1. Establish the planned DynamicEdgeConv + canonical event-local SupCon baseline on matched LC splits, with an explicit reproduction-versus-adaptation label.
2. Evaluate representation diagnostics on a larger fixed validation subset, without opening the final test split.
3. Compare documented readouts on the same frozen embeddings to isolate readout effects. Tune on development data only.
4. Compare the transformer and DynamicEdgeConv encoders with the same inputs, objective and readout before adding joint CLUE-parameter optimisation.

No model modules, raw data, existing run artefacts or remote jobs were modified by this inspection.
