# Shared grouping libraries

- [hgcal_lab](hgcal_lab/): LC contracts, selection manifests, prediction replay,
  encoders, losses, readouts and an earlier independent training framework.
- [hgcal_eval](hgcal_eval/): grouping metrics and saved-prediction readers used by
  that framework.

The raw CLUE adapter and learned-coordinate CLUE workflow no longer import these
packages: active contracts/manifests are in hgcal/data/, and prediction-store and
encoder code live in the respective workflows. Historical consumers, tests and
the grouping-lab command still use these preserved packages. The embedding
benchmark implements a separate runtime and evaluator. Existing Python
import names remain hgcal_lab and hgcal_eval. Keep their folders siblings.

The original development-machine scripts are in
[archive/grouping_lab_experiments/](../grouping_lab_experiments/).

From repo root: `python run.py grouping-lab --help`.
Existing tests, in a suitable environment:

```bash
PYTHONPATH=archive/grouping_lab/hgcal_lab:archive/grouping_lab/hgcal_eval python -m pytest archive/grouping_lab/hgcal_lab/tests archive/grouping_lab/hgcal_eval/tests -q
```
