"""First real-LC run of the independent lab on CLUEEEE JSONL data (CPU). Private data; results stay local.
Split is BY EVENT within the available files (not the RCS 80/12/8 file split) — label accordingly."""
import json, sys, time, glob
sys.path.insert(0, "/home/ubuntu/hgcal_eval")
import numpy as np, torch
from hgcal_eval.metrics import evaluate_event
from hgcal_lab.data.contract import read_jsonl_gz
from hgcal_lab.eval.extras import energy_attribution_ceiling, recall_at_k
from hgcal_lab.readout.clue import clue
from hgcal_lab.train.loop import Config, build_encoder, embed, fit

files = sorted(glob.glob("/home/ubuntu/hgcal_data/*.jsonl.gz"))
events = [e for f in files for e in read_jsonl_gz(f)]
rng = np.random.default_rng(0); idx = rng.permutation(len(events))
n = len(events); tr, va = idx[: int(.7 * n)], idx[int(.7 * n): int(.85 * n)]; te = idx[int(.85 * n):]
train, val, test = [events[i] for i in tr], [events[i] for i in va], [events[i] for i in te]
MAX_NODES = 256
def sub(es): return [e.subsample(MAX_NODES, np.random.default_rng(1000 + i)) for i, e in enumerate(es)]
train_s, val_s, test_s = sub(train), sub(val), sub(test)
print(f"files={len(files)} events={n} nodes/event median={int(np.median([len(e.energy) for e in events]))} groups median={np.median([len(set(e.labels[e.labels>=0])) for e in events])} cap={MAX_NODES}", flush=True)
grid = [(dc, rhoc, zs) for dc in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2) for rhoc in (1, 2, 4, 8, 16) for zs in (1.0,)]

def coords_geo(e, zs=1.0):
    c = e.graph_coordinates().copy(); c[:, 2] *= zs; return c
def ari_of(es, fn, dc, rhoc):
    return float(np.nanmean([evaluate_event(e.labels, clue(fn(e), e.clue_weights(), dc=dc, rhoc=rhoc), e.energy)["ari"] for e in es]))
def tune_then_test(name, fn, emb=None):
    best = max(grid, key=lambda g: ari_of(val_s, fn, g[0], g[1]))
    t0 = time.perf_counter()
    rows = [evaluate_event(e.labels, clue(fn(e), e.clue_weights(), dc=best[0], rhoc=best[1]), e.energy) for e in test_s]
    dt = (time.perf_counter() - t0) / len(test_s)
    res = {k: float(np.nanmean([r[k] for r in rows])) for k in ("ari", "pair_f1", "pair_precision", "pair_recall", "n_truth_groups", "n_pred_groups", "merge_rate", "split_rate", "energy_completeness", "energy_contamination", "noise_fraction")}
    res.update(dc=best[0], rhoc=best[1], sec_per_event=dt)
    if emb is not None: res["recall_at_10"] = float(np.mean([recall_at_k(emb(e), e.labels, 10) for e in test_s]))
    print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}), flush=True); return res

results = {"split": "by-event 70/15/15 within available files", "files": [f.split('/')[-1] for f in files], "events": n}
results["T0"] = {"energy_ceiling": float(np.mean([energy_attribution_ceiling(e.meta["e_by_label"])["ceiling"] for e in test_s if "e_by_label" in e.meta])) if "e_by_label" in test_s[0].meta else None}
results["G0_geometric"] = tune_then_test("G0", coords_geo)
for enc in ("dec", "dec_static", "attention"):
    cfg = Config(encoder=enc, epochs=10, k=16, embedding_dim=8, max_nodes=MAX_NODES)
    t0 = time.perf_counter(); meta = fit(cfg, train_s, val_s, f"/home/ubuntu/sprint/hgcal_runs_real/{enc}"); ttrain = time.perf_counter() - t0
    model = build_encoder(cfg); model.load_state_dict(torch.load(f"/home/ubuntu/sprint/hgcal_runs_real/{enc}/best.pt")); model.eval()
    cache = {}
    def emb(e, m=model, c=cache):
        if id(e) not in c: c[id(e)] = embed(m, e)
        return c[id(e)]
    results[enc] = tune_then_test(enc, emb, emb); results[enc].update(train_seconds=ttrain, n_params=meta["n_params"], best_val_loss=meta["best"]["val_loss"], epochs=cfg.epochs)
json.dump(results, open("/home/ubuntu/sprint/hgcal_real_results.json", "w"), indent=2); print("DONE")
