# Runnable workflows

| Folder | Input → operation | Root command |
|---|---|---|
| [embedding_benchmark](embedding_benchmark/) | CLUEEEE LC events → encoders → average-linkage/CLUE comparisons | `python run.py embedding --help` |
| [raw_clue_baseline](raw_clue_baseline/) | CaloEmbed-compatible HDF5 → raw-coordinate CLUE, without training | `python run.py raw-clue --help` |
| [learned_coordinates_clue](learned_coordinates_clue/) | CLUEEEE LC events → margin-trained local-attention coordinates → hard CLUE | `python run.py learned-clue --help` |

The first owns its runtime modules; the last two reuse ../shared/hgcal_lab/.
Dataset and metric contracts differ. Follow each guide rather than substituting
one workflow's data or scores into another. Each workflow owns its code,
dependencies, tests and operating guide. Reusable libraries belong in shared/.
