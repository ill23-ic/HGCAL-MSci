# Early grouping-lab experiments

These scripts ran synthetic and recorded layer-cluster experiments using the
original development machine's directories. The files retain the original
inputs, output paths and route names as research records.

| File | Experiment |
|---|---|
| `experiments_synthetic.py` | Synthetic comparison of encoder and loss routes |
| `experiments_real.py` | Comparison on the original real layer-cluster sample |
| `experiments_real_oc.py` | Object-condensation route on the same real sample |
| `experiments_real_ward.py` | Ward clustering on saved real-sample checkpoints |

For the runnable grouping framework and its options, use
`python run.py grouping-lab --help` from repository root.
