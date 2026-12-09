# Stage B2 campaign

Stage B2 is the corrected P1 smooth-kernel search on the archived epoch-84
Transformer readout. Candidates are selected on the calibration half only and
the final stage reports on the 600 reporting events; the test set is never
opened.

## Layout

B2 runs from a built source release, not this checkout. Build and upload with
`python tools/build_source_release.py --output <dir>` (see DEPLOYMENT.md); the
helper it writes installs the release under a NEW
`$HOME/HGCAL/experiment_code/<release>` directory. The frozen 6 December
release `clue-p1-b2-20261206-r1` and its results root are historical — do not
rerun into them.

## Environment

Set the results root once and keep it for every phase:

    export B2_ROOT="$HOME/HGCAL/attention_edgeconv_benchmark/results/clue-p1-b2-<new-id>"

`B2_ROOT` must be an absolute path, must not exist when `audit` runs, and must
not be the historical `clue-p1-b2-20261206-r1` root. Optional overrides, with
their CX3 defaults:

    B2_HISTORY        results/clue-p1-20261201          (Stage A + Stage B history)
    B2_ARCHIVE        results/four-family-20261128a/pure-and-controls
    B2_FROZEN_RELEASE experiment_code/clue-p1-20261201-022225bf429b

## Phases

Run each phase on the login node from the release directory:

    bash scripts/hpc/stage_b2.sh audit    # no PBS; verifies release, frozen
                                        # source and history, writes
                                        # audit/selected_scores.csv +
                                        # trial_coverage.csv — review them
    bash scripts/hpc/stage_b2.sh pilot    # PBS array 0-11%4; writes pilot/job_*/
    bash scripts/hpc/stage_b2.sh sweep    # gate validates pilot evidence and
                                        # prints walltime/memory before qsub
    bash scripts/hpc/stage_b2.sh final    # gate validates sweep evidence;
                                        # outputs land in $B2_ROOT/final

Between phases confirm `qstat` shows the array finished and each
`job_*/SUMMARY.json` reports `"status": "ok"` before submitting the next stage.

## Retry rules

- A failed `audit` leaves no `B2_ROOT` behind, so fix the cause and rerun the
  same path.
- `pilot`, `sweep` and `final` create a `submit-<phase>` receipt that acts as a
  submission lock. To resubmit a failed phase: check `qstat` that nothing is
  running, move the receipt plus that phase's partial output directory aside,
  then rerun the same command.

## Local testing

From the repository root, using the native CLUEstering site build:

    export HGCAL_CLUE_SITE="$PWD/.venv/lib/python3.11/site-packages"
    python run.py embedding test -v
