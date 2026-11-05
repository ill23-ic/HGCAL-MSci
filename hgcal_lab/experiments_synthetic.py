"""Synthetic end-to-end comparison on CPU: G0 (geometry+hard CLUE), truth ceiling T0, DEC/static/attention + SupCon.
Readout thresholds tuned on validation only; test evaluated once. Synthetic data => NOT a physics result."""
import json, sys, time
sys.path.insert(0, "/home/ubuntu/hgcal_eval")
import numpy as np, torch
from hgcal_eval.metrics import evaluate_event
from hgcal_lab.data.synthetic import make_dataset
from hgcal_lab.eval.extras import energy_attribution_ceiling, recall_at_k
from hgcal_lab.readout.clue import clue
from hgcal_lab.train.loop import Config, build_encoder, embed, fit

train = make_dataset(60, seed=1, points_per_layer=2, mixed_fraction=0.15, unknown_fraction=0.02, separation=4.0)
val = make_dataset(15, seed=2, points_per_layer=2, mixed_fraction=0.15, unknown_fraction=0.02, separation=4.0)
test = make_dataset(15, seed=3, points_per_layer=2, mixed_fraction=0.15, unknown_fraction=0.02, separation=4.0)
grid = [(dc, rhoc) for dc in (0.1, 0.2, 0.3, 0.5, 0.8) for rhoc in (1.0, 2.0, 4.0, 8.0)]

def ari_of(events, coords_fn, dc, rhoc):
    out = []
    for e in events:
        pred = clue(coords_fn(e), e.clue_weights(), dc=dc, rhoc=rhoc)
        out.append(evaluate_event(e.labels, pred, e.energy)["ari"])
    return float(np.nanmean(out))

def tune_then_test(name, coords_fn, emb_fn=None):
    best = max(grid, key=lambda g: ari_of(val, coords_fn, *g))
    t0 = time.perf_counter()
    rows = [evaluate_event(e.labels, clue(coords_fn(e), e.clue_weights(), dc=best[0], rhoc=best[1]), e.energy) for e in test]
    dt = (time.perf_counter() - t0) / len(test)
    res = {k: float(np.nanmean([r[k] for r in rows])) for k in ("ari", "pair_f1", "n_truth_groups", "n_pred_groups", "merge_rate", "split_rate", "energy_completeness", "energy_contamination")}
    res.update(dict(dc=best[0], rhoc=best[1], sec_per_event=dt))
    if emb_fn is not None:
        res["recall_at_10"] = float(np.mean([recall_at_k(emb_fn(e), e.labels, 10) for e in test]))
    print(name, json.dumps(res), flush=True)
    return res

results = {}
results["T0_ceiling"] = {"energy_ceiling": float(np.mean([energy_attribution_ceiling(e.meta["e_by_label"])["ceiling"] for e in test])),
                         "mixed_node_fraction": float(np.mean([energy_attribution_ceiling(e.meta["e_by_label"])["mixed_node_fraction"] for e in test]))}
print("T0", results["T0_ceiling"], flush=True)
results["G0_geometric"] = tune_then_test("G0", lambda e: e.graph_coordinates())
for enc in ("dec", "dec_static", "attention"):
    cfg = Config(encoder=enc, epochs=8, k=16, embedding_dim=8, max_nodes=256)
    t0 = time.perf_counter(); meta = fit(cfg, train, val, f"/home/ubuntu/sprint/hgcal_runs/{enc}"); ttrain = time.perf_counter() - t0
    model = build_encoder(cfg); model.load_state_dict(torch.load(f"/home/ubuntu/sprint/hgcal_runs/{enc}/best.pt"))
    cache = {}
    def emb(e, m=model, c=cache):
        key = id(e)
        if key not in c: c[key] = embed(m, e)
        return c[key]
    results[enc] = tune_then_test(enc, emb, emb)
    results[enc].update(train_seconds=ttrain, n_params=meta["n_params"], best_val_loss=meta["best"]["val_loss"])
json.dump(results, open("/home/ubuntu/sprint/hgcal_synthetic_results.json", "w"), indent=2)
print("DONE")
