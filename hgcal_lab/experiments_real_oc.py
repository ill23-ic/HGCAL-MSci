"""OC route on the same real-LC split as experiments_real.py; readout thresholds tuned on validation only."""
import json, sys, time, glob
sys.path.insert(0, "/home/ubuntu/hgcal_eval")
import numpy as np, torch
from hgcal_eval.metrics import evaluate_event
from hgcal_lab.data.contract import read_jsonl_gz
from hgcal_lab.eval.extras import recall_at_k
from hgcal_lab.losses.object_condensation import oc_readout
from hgcal_lab.train.loop import Config, build_encoder, embed_oc, fit
files = sorted(glob.glob("/home/ubuntu/hgcal_data/*.jsonl.gz")); events = [e for f in files for e in read_jsonl_gz(f)]
rng = np.random.default_rng(0); idx = rng.permutation(len(events)); n = len(events)
tr, va, te = idx[: int(.7*n)], idx[int(.7*n): int(.85*n)], idx[int(.85*n):]
sub = lambda es: [e.subsample(256, np.random.default_rng(1000 + i)) for i, e in enumerate(es)]
train_s, val_s, test_s = sub([events[i] for i in tr]), sub([events[i] for i in va]), sub([events[i] for i in te])
cfg = Config(encoder="dec", objective="oc", epochs=10, k=16, embedding_dim=8, max_nodes=256)
t0 = time.perf_counter(); meta = fit(cfg, train_s, val_s, "/home/ubuntu/sprint/hgcal_runs_real/dec_oc"); ttrain = time.perf_counter() - t0
model = build_encoder(cfg); model.load_state_dict(torch.load("/home/ubuntu/sprint/hgcal_runs_real/dec_oc/best.pt")); model.eval()
cache = {}
def pred(e):
    if id(e) not in cache: cache[id(e)] = embed_oc(model, e)
    return cache[id(e)]
grid = [(tb, td) for tb in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5) for td in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5)]
def ari_of(es, tb, td): return float(np.nanmean([evaluate_event(e.labels, oc_readout(*pred(e), t_beta=tb, t_d=td), e.energy)["ari"] for e in es]))
best = max(grid, key=lambda g: ari_of(val_s, *g))
rows = [evaluate_event(e.labels, oc_readout(*pred(e), t_beta=best[0], t_d=best[1]), e.energy) for e in test_s]
res = {k: float(np.nanmean([r[k] for r in rows])) for k in ("ari", "pair_f1", "pair_precision", "pair_recall", "n_truth_groups", "n_pred_groups", "merge_rate", "split_rate", "energy_completeness", "energy_contamination", "noise_fraction")}
res.update(t_beta=best[0], t_d=best[1], val_ari=ari_of(val_s, *best), recall_at_10=float(np.mean([recall_at_k(pred(e)[0], e.labels, 10) for e in test_s])), train_seconds=ttrain, n_params=meta["n_params"], best_val_loss=meta["best"]["val_loss"], beta_mean=float(np.mean([pred(e)[1].mean() for e in test_s])))
print("dec_oc", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}), flush=True)
r = json.load(open("/home/ubuntu/sprint/hgcal_real_results.json")); r["dec_oc"] = res; json.dump(r, open("/home/ubuntu/sprint/hgcal_real_results.json", "w"), indent=2); print("DONE")
