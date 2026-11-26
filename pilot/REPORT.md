# Pilot delivery record — 8 November 2026

Implemented locally on `baseline/reproducible-cluestering`, starting at `cb0d68c`.
No commit, push, PR modification, remote transfer or HPC job submission was performed.
Original supplied CLUEEEE files and external CaloEmbed sources were only read.

## Dataset evidence

Full executable audit: 100 compressed files, 10,000 events, 16,237,183 LCs,
29 unknown associations and zero repeated run/lumi/event tuples. LC array alignment,
finite coordinates and energies, nonnegative energies, integer labels and valid
event-local generator indices passed. Per-file counts and original data hashes are
in ignored `local/pilot-data/audit.json` and `splits.json`.

The extraction manifest SHA256 is
`1091faa0566b6f832fcafd3d1893844d9201129b47a7d4b53cf7b14b579d2b02`.
It records Max's `mmarriot/ic/closeby_pions_pu0/closeby` EOS path, 100 successful
extractions and `/afs/cern.ch/work/b/bmaier/public/clueeee/` destinations.
The supplied notebook explicitly describes inferred kinematic CP-to-GEN matching.
It does not provide the extraction code or a verified link to d5/d7. See the
compatibility table in `README.md`; treating this JSON as Max's HDF5 would lose
the distinction between generator indices and CaloParticle fractional truth.

## Actual local execution

Environment: project `.venv`, Python 3.11, PyTorch 2.6.0 (installed for this task),
NumPy 2.2.6, CLUEstering 2.14.0, CPU serial readout. This is a Mac CPU result,
not an Imperial GPU result. The HPC setup keeps NumPy below 2 for its older
previously documented CUDA PyTorch module.

Run: `local/hardpilot-cpu-smoke/`, eight supplied training events and four validation
events, one validation event from each multiplicity, label-blind caps of 256 LCs,
two epochs, seed 42, fixed hashed chunk split. No test-event decoding during training.

| Quantity | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Training margin loss | 8.070890 | 7.117236 |
| Validation margin loss | 7.651728 | 6.857172 |
| Maximum gradient norm before clipping | 12.640984 | 12.923613 |

Best checkpoint: epoch 2, selected by validation margin loss; reloaded successfully.
All four validation records include learned coordinates, original LC indices,
source/selection hashes, generator labels, energies and all three hard-CLUE outputs.

| Same selected validation inputs | Mean hard-label pair F1 | Mean clusters/event |
|---|---:|---:|
| Scaled raw xyz, untuned fixed CLUE | 0.541624 | 2.0 |
| Untrained latent, fixed CLUE | 0.549596 | 1.0 |
| Trained latent, fixed CLUE | 0.549596 | 1.0 |

**The trained readout still merges every validation event into one cluster.**
Its pair F1 equals the all-merged control. The small numeric F1 advantage over the
untuned raw check is not evidence of useful separation or improved reconstruction.
Two epochs on eight capped events are a software smoke test. Decreasing margin loss
does not establish a useful CLUE operating point. Known-energy coverage is an
assignment diagnostic, not reconstructed energy response or fractional truth purity.

Epoch timing after initial imports was about 3 seconds total on this Mac; first
CLUE imports additionally built a Matplotlib font cache. Neither number predicts
GPU throughput, PBS queue time or completion of the larger pilot.

## Verification

- 6 new pilot invariants and 5 existing model/loss tests passed (11 total).
- Baseline, selection-manifest and LC-contract tests passed (33 total).
- Combined: **44 passed**. Existing Matplotlib/pyparsing deprecation warnings remain.
- PBS/setup scripts passed `bash -n`; Python compilation passed.
- Existing normalised encoder behaviour remains the default and passed regression checks.

The tests exercise true established CLUE on two known separated clouds, Euclidean
output scale, unknown-label masking, margin geometry, outlier-aware diagnostics,
label-blind selections, event sampling across multiplicities, and existing baseline
reference agreement. The local smoke supplies the end-to-end training/reload check.

## What remains unverified

Read-only SSH reached `login.cx3.hpc.imperial.ac.uk` but returned
`Permission denied (password,hostbased)`. No authenticated session was available.
This matches RCS's documented password-authentication requirement; no password was
requested or handled by the assistant. Current account modules, scheduler state,
remote data presence and CUDA execution remain unverified. No job ID is claimed.

The prepared PBS script requests one GPU, four CPUs and 24 GB, with a fifteen-minute
smoke override or a bounded one-hour pilot. Its module name comes from earlier
project evidence. The pinned CLUE Linux wheel requires glibc >=2.34; the setup
fails rather than compiling on a login node if incompatible. Run the supplied
interactive setup and smoke first. Full commands are in `README.md`.

Neither Max's real HDF5 baseline nor physics validation has been reproduced.
Next scientifically useful work is larger training with validation diagnostics,
checking latent spread/group separation, tuning raw and learned CLUE separately
on validation, then full-event evaluation on verified truth. Validate the original
extraction and obtain fractional LC-to-CP truth before claiming physics performance.
