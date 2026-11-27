"""Ward-linkage (CML v2 readout) on the saved real-LC lab models; threshold tuned on validation only."""
import json, sys, glob
sys.path.insert(0, "/home/ubuntu/hgcal_eval")
import numpy as np, torch
from hgcal_eval.metrics import evaluate_event
from hgcal_lab.data.contract import read_jsonl_gz
from hgcal_lab.readout.ward import ward_readout
from hgcal_lab.train.loop import Config, build_encoder, embed
files = sorted(glob.glob("/home/ubuntu/hgcal_data/*.jsonl.gz")); events = [e for f in files for e in read_jsonl_gz(f)]
rng = np.random.default_rng(0); idx = rng.permutation(len(events)); n = len(events)
va, te = idx[int(.7*n): int(.85*n)], idx[int(.85*n):]
sub = lambda es: [e.subsample(256, np.random.default_rng(1000 + i)) for i, e in enumerate(es)]
val_s, test_s = sub([events[i] for i in va]), sub([events[i] for i in te])
grid = (0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0)
out = {}
for enc in ("dec", "dec_static", "attention"):
    cfg = Config(encoder=enc, epochs=10, k=16, embedding_dim=8, max_nodes=256)
    model = build_encoder(cfg); model.load_state_dict(torch.load(f"/home/ubuntu/sprint/hgcal_runs_real/{enc}/best.pt")); model.eval()
    Z_val = [embed(model, e) for e in val_s]; Z_te = [embed(model, e) for e in test_s]
    ari = lambda Z, es, t: float(np.nanmean([evaluate_event(e.labels, ward_readout(z, t), e.energy)["ari"] for z, e in zip(Z, es)]))
    best = max(grid, key=lambda t: ari(Z_val, val_s, t))
    rows = [evaluate_event(e.labels, ward_readout(z, best), e.energy) for z, e in zip(Z_te, test_s)]
    res = {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in ("ari", "pair_f1", "pair_precision", "pair_recall", "n_truth_groups", "n_pred_groups", "merge_rate", "split_rate")}
    res["threshold"] = best; res["val_ari"] = round(ari(Z_val, val_s, best), 4); out[f"{enc}_ward"] = res
    print(enc, "ward", json.dumps(res), flush=True)
r = json.load(open("/home/ubuntu/sprint/hgcal_real_results.json")); r.update(out); json.dump(r, open("/home/ubuntu/sprint/hgcal_real_results.json", "w"), indent=2); print("DONE")
