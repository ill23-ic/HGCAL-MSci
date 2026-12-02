# Shared grouping libraries

- [hgcal_lab](hgcal_lab/): LC contracts, selection manifests, prediction replay,
  encoders, losses, readouts and an earlier independent training framework.
- [hgcal_eval](hgcal_eval/): grouping metrics and saved-prediction readers used by
  that framework.

The raw CLUE adapter and learned-coordinate CLUE workflow reuse hgcal_lab. The
embedding benchmark implements a separate runtime and evaluator. Existing Python
import names remain hgcal_lab and hgcal_eval. Keep their folders siblings.

The original development-machine scripts are in
[archive/grouping_lab_experiments/](../archive/grouping_lab_experiments/).

From repo root: `python run.py grouping-lab --help`.
Existing tests, in a suitable environment:

```bash
PYTHONPATH=shared/hgcal_lab:shared/hgcal_eval python -m pytest shared/hgcal_lab/tests shared/hgcal_eval/tests -q
```
