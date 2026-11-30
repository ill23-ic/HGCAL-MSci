# HGCAL MSci

Transformer and DynamicEdgeConv research, with the inherited Devin work kept separately.

| Folder | Contents | Start here |
|---|---|---|
| [`current/`](current/) | Our encoder benchmark, next-experiment pipeline, raw CaloEmbed baseline and hard-CLUE pilot | [Current work guide](current/README.md) |
| [`devin/`](devin/) | Earlier lab/evaluation framework, original wrapper, handoffs and historical notebook | [Inherited workflow](devin/README.md) |

## Current experiments

The main workflow is [`current/attention_edgeconv_benchmark/`](current/attention_edgeconv_benchmark/).
Read [COMPLETE_RUNS.md](current/attention_edgeconv_benchmark/docs/COMPLETE_RUNS.md) for the current
experiment menus, resume rules and resource pilot, and
[RUN_IMPLEMENTATION_AUDIT.md](current/attention_edgeconv_benchmark/docs/RUN_IMPLEMENTATION_AUDIT.md)
for implementation and verification limits.

From the repository root, using an existing environment:

```bash
cd current/attention_edgeconv_benchmark
python run.py experiments --help
python run.py test -v
```

The benchmark is self-contained. The older [raw baseline](current/baseline/README.md)
and [hard-CLUE pilot](current/pilot/README.md) still reuse utilities in
`current/hgcal_lab/`; their entry points load that dependency explicitly:

```bash
python current/run_baseline.py --help
python current/run_pilot.py --help
```

## Layout and provenance

The 27 November 2026 reorganisation groups work by workflow and project history.
`devin/` means inherited material, not a claim that every line was authored by Devin.
Those utilities include later fixes, including the pilot's optional unnormalised output.
`current/` includes the November 8 baseline/pilot as well as the later benchmark.
Git history retains the original paths; commit `3e64c5e` is the complete pre-cleanup layout.

The move map and pre-edit file hashes are in [current/REORGANISATION.csv](current/REORGANISATION.csv).
On 30 November 2026 `devin/hgcal_lab/` and `devin/hgcal_eval/` moved to `current/`;
that CSV keeps their 27 November paths.
Historical report contents are preserved. The benchmark's later internal cleanup is
recorded in [its own path map](current/attention_edgeconv_benchmark/docs/REORGANISATION.csv);
its six pinned core source files remain unchanged. Source manifests
from older runs remain descriptions of their original checkout, not this reorganised tree.

Existing `local/`, `.venv/`, data, checkpoints and results remain at their existing
locations and are excluded from Git. No HPC directory was reorganised or synchronised.
Do not apply this layout over an HPC working tree or existing run output; use a new
checkout or the documented source-only release workflow.

For the inherited wrapper, submit from repository root with `qsub devin/submit.pbs`
or invoke `python devin/train.py --help`. Its default runtime/config/output paths
still use repository-root `local/`. Inherited documents retain dated commands and
environment recipes; they are historical guidance, not a request to install anything.
