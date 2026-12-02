# Transformer versus DynamicEdgeConv timing

> Paths updated on 27 November 2026. Run commands from the benchmark root
> (the directory containing `run.py`). For deployment, set `CODE` to a new
> structured release directory; see [deployment](DEPLOYMENT.md). Scientific
> evidence and verification limits below retain their recorded dates.

Old loss curves already record per-model training and validation wall time each
epoch. Training includes forward, loss, backward, optimizer and training-loop
overhead (including periodic checkpoints). Validation includes forward plus
loss. Neither is isolated inference time. Old timers were not explicitly CUDA
synchronized at each boundary; interpret them as approximate workflow timings.

Recover the historical timing comparison without running any models:

```bash
python run.py timing history --results-dir results --output-dir timing_reports
```

Outputs are `training_timing_summary.csv` and `training_timing_by_epoch.csv`.
Mean training ms/update is total training seconds divided by total optimizer
updates, times 1,000. It is not a separately recorded duration for every old step.
The meeting-review notebook's final timing cell independently reads these raw
curves and plots epoch-mean update time. Run that cell on CX3 to include all saved
sweeps; only the original 20-epoch full run's raw timing curves are available
locally. Existing notebook results are preserved.

## Measure forward-only inference on existing checkpoints

Use a complete structured release (see [deployment](DEPLOYMENT.md)) for the benchmark
directory, alongside the current runtime. This benchmark requires no retraining
and never alters weights or old results. It adds a fresh timing subdirectory.

On CX3, submit an allocated GPU timing job for a completed run, for example the
60-epoch reference:

```bash
cd "$CODE"  # new structured release directory, not the historical working tree
export HGCAL_MODULE=PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export HGCAL_PYTHON="$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python"
run_dir=$(find "$PWD/results/13214.pbs-8" -mindepth 1 -maxdepth 1 -type d -name 'full-*' -print -quit)
if test -n "$run_dir" && test -f "$run_dir/PASS.json"; then
    export HGCAL_TIMING_RUN_DIR="$run_dir"
    qsub -v HGCAL_MODULE,HGCAL_PYTHON,HGCAL_TIMING_RUN_DIR scripts/hpc/run_inference_timing.pbs
else
    echo 'Completed reference run not found'
fi
```

If `HGCAL_DATA_DIR` overrides the data path, export it and include it in `qsub -v`.
Choose a different completed PBS run directory to time another configuration.

The measurement uses each model's saved best checkpoint, the same seeded sample
of up to 64 validation events, matching batches and precision, five warmup
forwards per model, then ten repeats. Model order alternates. Both encoders are
in evaluation mode with gradients disabled. CUDA events and synchronization
measure completed forward work. CPU timing is supported explicitly for testing,
but cannot establish GPU performance. Inputs reside on the GPU before timing;
loading, transfers, normalization, loss, backward, optimizer and clustering are
excluded. Unknown-truth LCs remain in encoder inputs just as in the original run.

The saved sample's original LC indices and fingerprints must match the original
manifest. Test records are not opened. Default batch size is the run's recorded
microbatch (or original batch size). Batch size can be overridden explicitly via
the Python CLI when in a GPU allocation.

Find results at `<full-run>/inference-timing-*/summary.json` and `batches.csv`.
Reports include mean/median/p95 batch latency and amortized ms/event, actual LC
counts, checkpoint epoch, device, precision, warmup and sampled event IDs. Per
event time is batch latency divided across events, not single-event latency.
This is a new measurement of old weights; it does not reconstruct forward time
at every historical training step. Compare hardware, cap, batch size, precision
and workload alongside timing. A full reconstruction benchmark would also time
clustering separately.
