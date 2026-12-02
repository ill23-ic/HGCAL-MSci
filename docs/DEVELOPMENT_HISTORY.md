# Development history

Reconstructed on 1 December 2026 from local Git, dated reports, project records,
Obsidian and historical chat records. Dates establish documented activity or
existence, not exact first creation or individual authorship. Several stages
were committed together.

| Documented period | Development | Git record |
|---|---|---|
| By 29–30 October | Supplied CLUEEEE wrapper; completed RCS training with shower merging | Imported on 5 November |
| By 5 November | Independent lab/evaluator; PBS hardening, sampling fixes, manifests and replay | a827de8 and later fixes; delivery 1dd424f/2e04ac9 |
| 8 November | Raw-coordinate CaloEmbed adapter and synthetic reference checks | cb0d68c |
| 8 November | Margin-trained 3D coordinates plus hard CLUE; small CPU smoke still merged events | Later included in 3e64c5e |
| 17–19 November | Paired Transformer/DynamicEdgeConv benchmark and cap/budget/architecture sweeps | Later included in 3e64c5e |
| 19–22 November | Uncapped workflow and consolidated meeting/report analysis | Tooling later in 3e64c5e; reports largely outside repo |
| 23 November | Transformer-only control replay and continuation study | Later included in 3e64c5e |
| 25 November | Objectives, controlled jobs, readouts, profiling and guarded resume | Later included in 3e64c5e |
| 26 November | Bulk catch-up of 74 changed/new files | 3e64c5e |
| 27 November | Historical/current split and benchmark internal organisation | 5a06c48 / 4d69b58 |
| 27–28 November | Uncapped Transformer campaign and pure/common CLUE plus Max routes | Committed 30 November as e52a40d |
| 30 November | Shared packages moved beside consumers; main merges | 3bbabbb; main merge 9bb26d5 |
| 1 December | Functional workflow/shared/archive layout and descriptive CLI | Local uncommitted reorganisation |

The earlier lab remains a dependency of the raw adapter and learned-coordinate
workflow. The mid-November benchmark is separate code that the later
Transformer/CLUE/Max experiments extend. This is not one linear replacement chain.

Evidence preserved in the 8 November [raw baseline report](../workflows/raw_clue_baseline/REPORT.md),
[learned-coordinate report](../workflows/learned_coordinates_clue/REPORT.md), and
[original run/lab notes](../archive/clueeee_reproduction/). Git retains old paths
and history across the layout changes.
