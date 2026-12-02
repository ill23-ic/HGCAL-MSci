# Runnable workflows

| Folder | Input → operation | Root command |
|---|---|---|
| [embedding_benchmark](embedding_benchmark/) | CLUEEEE LC events → encoders → average-linkage/CLUE comparisons | `python run.py embedding --help` |
| [raw_clue_baseline](raw_clue_baseline/) | CaloEmbed-compatible HDF5 → raw-coordinate CLUE, without training | `python run.py raw-clue --help` |
| [learned_coordinates_clue](learned_coordinates_clue/) | CLUEEEE LC events → margin-trained local-attention coordinates → hard CLUE | `python run.py learned-clue --help` |

All workflows own their runners; shared active data/metrics live in ../hgcal/.
The historical grouping packages now live under ../archive/grouping_lab/.
Dataset and metric contracts differ. Follow each guide rather than substituting
one workflow's data or scores into another. Each workflow owns its code,
dependencies, tests and operating guide. Reusable active libraries belong in hgcal/.
