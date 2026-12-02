# hgcal_lab — independent HGCAL layer-cluster grouping lab (DRAFT, not committed anywhere)

Written from scratch by Devin for Isaac Lai's MSci project (30 Oct 2026). Imports nothing from the
supplied CLUEEEE modules (Benedict's code) or from `mmarriot/hgcal_gnn` (reference only). It reads the
CLUEEEE JSONL.gz schema and applies the same label-blind feature transform so that the "from-scratch"
route and the "extend CLUEEEE" route can be compared on identical inputs, splits and evaluator.

Status labels: everything here is an **LC adaptation** of Marriott-Clarke et al. (arXiv 2603.23356v2);
the paper's hit-level benchmark data are not available, so no "reproduction of the paper" is claimed.

| Module | Content | Tests |
|---|---|---|
| `data/contract.py` | `Event` dataclass, JSONL.gz reader/writer, baseline-matching features, label-blind subsample | hand values |
| `data/synthetic.py` | overlapping-shower generator with mixed-LC and unknown-label fractions | property tests |
| `models/dynamic_edgeconv.py` | DynamicEdgeConv encoder in CML-v2 shape; kNN rebuilt in latent space each layer; `static_graph` control | neighbour recomputation, permutation equivariance, gradients |
| `models/local_attention.py` | kNN local multi-head attention encoder with relative-position bias (transformer route) | equivariance, locality, gradients |
| `losses/supcon.py` | Khosla Eq.2 SupCon (event-local, unknown excluded) + "provided" variant for parity | 3-node hand calculation |
| `readout/clue.py` | hard CLUE in any dimension (NumPy, deterministic ties) | two-blob and chain fixtures |
| `readout/soft_clue.py` | own differentiable CLUE relaxation (absorbing-chain solve) | conservation, separation, parameter gradients |
| `readout/audit.py` | audit harness for any soft clusterer: conservation, autograd vs finite difference, soft→hard gap, permutation invariance, timing | run on own relaxation |
| `train/loop.py` | seeded trainer (AdamW, accumulation, clipping, checkpoint + run.json metadata) | 4-config CPU smoke |
| `eval/extras.py` | Recall@k, Contamination@k (CML-style), energy-attribution ceiling | hand values |

Metrics for grouping quality (ARI, pair P/R/F1, merge/split, energy proxies, k-NN
purity) live in the sibling [hgcal_eval/](../hgcal_eval/) package. Run the lab
from repository root with `python run.py grouping-lab --help`.

See the [shared library guide](../README.md) for test commands.

## Audit finding worth raising with supervisors
In a blob of near-equal densities the soft relaxation's root distribution is diffuse unless density ties
are broken with a tie-break term much larger than the density temperature (coassignment inside a blob:
0.10 at t_r=0.5/no tie-break vs 0.74 at t_r=0.02/tie_break=0.2). The supplied soft CLUE uses
`tie_break=1e-3` with `density_temperature=0.5` (config.json), the opposite regime. Whether this explains
the saved all-merged CLUEEEE run is a hypothesis to test on CLUEEEE itself, not a result.
