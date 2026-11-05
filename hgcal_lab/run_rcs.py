"""One-command lab comparison for RCS (or CPU smoke). Stratified FILE split 80/12/8 per sample directory
(same rule as the CLUEEEE baseline, seed 42), full events unless --max-nodes, GPU if available.
Routes: G0 geometry+CLUE; DEC / DEC-static / attention + SupCon with CLUE and Ward readouts; DEC + OC.
Readout thresholds tuned on validation only; test evaluated once per route (--no-test for dev runs).
Node cap: resampled per epoch for training and fixed per event for evaluation (baseline parity).
Writes <run-dir>/results.json. Private data; nothing here uploads anything."""
from __future__ import annotations

import argparse, json, platform, sys, time, traceback
from pathlib import Path

import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hgcal_eval"))
from hgcal_eval.metrics import adjusted_rand_index, evaluate_event  # noqa: E402
from hgcal_lab.data.contract import read_jsonl_gz  # noqa: E402
from hgcal_lab.eval.extras import recall_at_k  # noqa: E402
from hgcal_lab.losses.object_condensation import oc_readout  # noqa: E402
from hgcal_lab.readout.clue import clue  # noqa: E402
from hgcal_lab.readout.ward import ward_readout  # noqa: E402
from hgcal_lab.train.loop import Config, build_encoder, embed, embed_oc, fit  # noqa: E402

KEYS = ("ari", "pair_f1", "pair_precision", "pair_recall", "n_truth_groups", "n_pred_groups", "merge_rate", "split_rate", "energy_completeness", "energy_contamination", "noise_fraction")


def split_files(data_dir: Path, seed: int = 42) -> dict[str, list[Path]]:
    files = sorted(data_dir.rglob("*.jsonl.gz"))
    groups: dict[str, list[Path]] = {}
    for p in files:
        groups.setdefault(p.relative_to(data_dir).parts[0] if p.parent != data_dir else "flat", []).append(p)
    rng = np.random.default_rng(seed)
    per_split: dict[str, list[list[Path]]] = {k: [] for k in ("train", "val", "test")}
    for name, paths in sorted(groups.items()):
        paths = [paths[i] for i in rng.permutation(len(paths))]
        nv, nt = max(1, round(0.12 * len(paths))), max(1, round(0.08 * len(paths)))
        if len(paths) < 3:  # smoke with few files: split by event instead
            print(f"WARNING: sample '{name}' has {len(paths)} file(s) (<3); "
                  "falling back to pooled by-event split for ALL samples", flush=True)
            return {}
        per_split["val"].append(paths[:nv]); per_split["test"].append(paths[nv:nv + nt]); per_split["train"].append(paths[nv + nt:])
    out = {k: [] for k in ("train", "val", "test")}
    for split, group_lists in per_split.items():
        i = 0  # round-robin interleave so a small --max-events still covers every sample
        while any(i < len(g) for g in group_lists):
            for g in group_lists:
                if i < len(g):
                    out[split].append(g[i])
            i += 1
    return out


def load(paths, max_events):
    """Stream events lazily. With a cap, pull events round-robin across the (already
    sample-interleaved) file list so a small max_events covers every sample directory."""
    if not max_events:
        return [e for p in paths for e in read_jsonl_gz(p)]
    readers = [read_jsonl_gz(p) for p in paths]
    es: list = []
    active = readers
    while active and len(es) < max_events:
        survivors = []
        for g in active:
            if len(es) >= max_events:
                break
            e = next(g, None)
            if e is not None:
                es.append(e)
                survivors.append(g)
        active = survivors
    return es


def summarise(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-nodes", type=int, default=0, help="0 = full events")
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--routes", default="g0,dec,dec_static,attention,dec_oc")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-test", action="store_true",
                    help="dev mode: tune and report on validation only; the test split is not loaded")
    ap.add_argument("--overwrite", action="store_true", help="allow reusing a non-empty run directory")
    a = ap.parse_args()
    if a.run_dir.exists() and any(a.run_dir.iterdir()) and not a.overwrite:
        sys.exit(f"run dir {a.run_dir} is not empty; pass --overwrite or choose a fresh --run-dir")
    a.run_dir.mkdir(parents=True, exist_ok=True)
    sp = split_files(a.data_dir, a.seed)
    if sp:
        train, val = (load(sp[k], a.max_events) for k in ("train", "val"))
        test = [] if a.no_test else load(sp["test"], a.max_events)
        split_desc = {k: [str(p.relative_to(a.data_dir)) for p in v] for k, v in sp.items()}
    else:
        es = load(sorted(a.data_dir.rglob("*.jsonl.gz")), a.max_events)
        idx = np.random.default_rng(a.seed).permutation(len(es)); n = len(es)
        train, val = [es[i] for i in idx[: int(.7 * n)]], [es[i] for i in idx[int(.7 * n): int(.85 * n)]]
        test = [] if a.no_test else [es[i] for i in idx[int(.85 * n):]]
        split_desc = "by-event 70/15/15 (fewer than 3 files per sample)"

    def eval_view(es):
        """Fixed node-cap subset per event for metric evaluation (the baseline evaluates on a
        fixed subsample; training resamples each epoch inside fit())."""
        return [e.subsample(a.max_nodes, np.random.default_rng(a.seed + i)) for i, e in enumerate(es)] if a.max_nodes else es

    val_eval, test_eval = eval_view(val), eval_view(test)
    res = {"split": split_desc, "n_events": {"train": len(train), "val": len(val), "test": len(test)}, "max_nodes": a.max_nodes,
           "device": a.device, "torch": torch.__version__, "host": platform.node(), "epochs": a.epochs, "seed": a.seed,
           "test_evaluated": not a.no_test,
           "node_cap": {"train": "resampled each epoch", "eval": "fixed subset per event"} if a.max_nodes else "off"}
    print(json.dumps({k: res[k] for k in ("n_events", "max_nodes", "device")}), flush=True)
    clue_grid = [(dc, r) for dc in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2) for r in (1, 2, 4, 8, 16, 32)]
    ward_grid = (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)

    def tune(es_val, es_test, fn_pred, grid, readout, tag):
        if not es_val:
            raise ValueError("empty validation set: nothing to tune or report on")
        best = max(grid, key=lambda g: float(np.nanmean([adjusted_rand_index(e.labels, readout(fn_pred(e), e, g)) for e in es_val])))
        eval_set, prefix = (es_test, "") if es_test else (es_val, "val_")  # --no-test: report val metrics
        t0 = time.perf_counter(); rows = [evaluate_event(e.labels, readout(fn_pred(e), e, best), e.energy) for e in eval_set]
        out = {prefix + k: v for k, v in summarise(rows).items()}
        out.update(params=best, sec_per_event_readout=(time.perf_counter() - t0) / max(len(eval_set), 1))
        print(tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}), flush=True); return out

    clue_ro = lambda z, e, g: clue(z, e.clue_weights(), dc=g[0], rhoc=g[1])
    ward_ro = lambda z, e, g: ward_readout(z, g)
    results_path = a.run_dir / "results.json"

    def save():
        tmp = results_path.with_name(results_path.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=2))
        tmp.replace(results_path)  # atomic on the same filesystem

    def guarded(tag, fn):
        """Run one route; on failure record the traceback in results and continue."""
        try:
            fn()
        except Exception:
            res[f"{tag}_error"] = traceback.format_exc(limit=5)
            print(tag, "FAILED:", res[f"{tag}_error"].strip().splitlines()[-1], flush=True)
        save()

    def run_g0():
        res["g0_clue"] = tune(val_eval, test_eval, lambda e: e.graph_coordinates(), clue_grid, clue_ro, "g0_clue")

    def run_encoder(enc):
        cfg = Config(encoder=enc, objective="supcon", epochs=a.epochs, k=16, embedding_dim=8, max_nodes=a.max_nodes or 10**9, device=a.device, seed=a.seed)
        t0 = time.perf_counter(); meta = fit(cfg, train, val, a.run_dir / enc); tt = time.perf_counter() - t0
        model = build_encoder(cfg); model.load_state_dict(torch.load(a.run_dir / enc / "best.pt", map_location=a.device, weights_only=True)); model.to(a.device).eval()
        cache = {}
        def z_of(e, m=model, c=cache):
            if id(e) not in c: c[id(e)] = embed(m, e, a.device)
            return c[id(e)]
        eval_es = test_eval or val_eval
        t0 = time.perf_counter(); [z_of(e) for e in eval_es]; inf = (time.perf_counter() - t0) / max(len(eval_es), 1)
        res[f"{enc}_clue"] = tune(val_eval, test_eval, z_of, clue_grid, clue_ro, f"{enc}_clue")
        res[f"{enc}_ward"] = tune(val_eval, test_eval, z_of, ward_grid, ward_ro, f"{enc}_ward")
        res[enc] = {"train_seconds": tt, "n_params": meta["n_params"], "best_val_loss": meta["best"]["val_loss"], "sec_per_event_inference": inf,
                    "recall_at_10": float(np.mean([recall_at_k(z_of(e), e.labels, 10) for e in eval_es]))}

    def run_oc():
        cfg = Config(encoder="dec", objective="oc", epochs=a.epochs, k=16, embedding_dim=8, max_nodes=a.max_nodes or 10**9, device=a.device, seed=a.seed)
        t0 = time.perf_counter(); meta = fit(cfg, train, val, a.run_dir / "dec_oc"); tt = time.perf_counter() - t0
        model = build_encoder(cfg); model.load_state_dict(torch.load(a.run_dir / "dec_oc" / "best.pt", map_location=a.device, weights_only=True)); model.to(a.device).eval()
        cache = {}
        def xb(e, m=model, c=cache):
            if id(e) not in c: c[id(e)] = embed_oc(m, e, a.device)
            return c[id(e)]
        oc_grid = [(tb, td) for tb in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5) for td in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5)]
        res["dec_oc"] = tune(val_eval, test_eval, xb, oc_grid, lambda p, e, g: oc_readout(p[0], p[1], t_beta=g[0], t_d=g[1]), "dec_oc")
        res["dec_oc"].update(train_seconds=tt, n_params=meta["n_params"], best_val_loss=meta["best"]["val_loss"])

    routes = a.routes.split(",")
    if "g0" in routes:
        guarded("g0", run_g0)
    for enc in ("dec", "dec_static", "attention"):
        if enc in routes:
            guarded(enc, lambda e=enc: run_encoder(e))
    if "dec_oc" in routes:
        guarded("dec_oc", run_oc)
    save()
    failures = [k for k in res if k.endswith("_error")]
    if failures:
        print("FAILED ROUTES:", ", ".join(failures), flush=True)
    print("DONE", results_path)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
