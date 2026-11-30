# hgcal_eval

Readout-agnostic metrics for shower grouping on HGCAL layer clusters
(ARI, pair precision/recall/F1, group counts with merge/split rates,
energy-weighted completeness/contamination proxies, k-NN embedding purity).
Pure NumPy. Does not import or modify CLUEEEE or hgcal_gnn.

```bash
python -m pytest tests/ -q
```

Status: DRAFT (30 Oct 2026), unreviewed; expectations in tests are hand-derived.
