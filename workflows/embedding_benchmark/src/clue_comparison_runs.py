"""Frozen hgu100 comparison additions; validation only, no scheduler actions."""

import argparse
import gzip
import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import metrics as frozen_metrics
import numpy as np
import torch
from data import batch_indices, collate, epoch_order, stable_seed
from eta_phi_transformer import BIAS_KINDS, INPUT_SETS, EtaPhiTransformer
from evaluate import (
    EvalConfig,
    infer_events,
    load_model,
    score_partition,
    tune_threshold,
)
from io_utils import sha256, write_csv, write_json
from latent_diagnostics import clean_json, cluster_geometry
from max_geo_adapter import PIN, MaxEncoder
from metrics import build_linkage, cut_tree
from models import ModelConfig
from spatial_transformer import SpatialConfig, SpatialTransformer
from train import TrainConfig, TrainingRun
from transformer_study import scan_frozen, update_boundaries, validate_source

ROOT = Path(__file__).resolve().parents[1]
TRAINED_COMMANDS = ("max", "spatial", "eta_phi")


def reference(source, *, check_runtime=True):
    plan = json.loads((ROOT / "configs/transformer_study_plan.json").read_text())
    source, config, manifest, digest = validate_source(
        source, plan, check_runtime=check_runtime
    )
    if config["train"].get("microbatch_size", 8) != 8 or any(
        manifest["scan_limits"][s] is not None for s in ("train", "val")
    ):
        raise ValueError("Require full uncapped historical cohort and microbatch 8")
    return source, config, manifest, digest


def attach_physical(data_dir, entries, events):
    """Read exact float32 detector XYZ and optional GEN metadata, not x/300 inversion."""
    by_file = {}
    for entry, e in zip(entries, events, strict=True):
        by_file.setdefault(entry["file"], {})[entry["line_index"]] = (entry, e)
    for file, wanted in by_file.items():
        with gzip.open(data_dir / file, "rb") as stream:
            for line_index, line in enumerate(stream):
                if line_index not in wanted:
                    continue
                entry, e = wanted.pop(line_index)
                if hashlib.sha256(line).hexdigest() != entry["record_sha256"]:
                    raise ValueError(
                        "Raw record changed during physical-coordinate export"
                    )
                record = json.loads(line)
                lc = record["layer_clusters"]
                e.physical_xyz = np.column_stack(
                    [lc[k] for k in ("x", "y", "z")]
                ).astype(np.float32)[entry["selected_indices"]]
                e.generator = {
                    k: np.asarray(v)
                    for k, v in record.get("genparticles", {}).items()
                    if isinstance(v, list)
                }
                if not wanted:
                    break
        if wanted:
            raise ValueError("Missing original physical records")


def native_clue(points, energy, parameters):
    from importlib.metadata import version

    import CLUEstering

    if version("CLUEstering") != "2.14.0":
        raise ValueError("Validated API requires CLUEstering 2.14.0")
    if "cpu serial" not in CLUEstering.backends:
        raise ValueError("CLUE cpu serial backend unavailable")
    if len(points) == 0:
        return np.empty(0, dtype=np.int64)
    c = CLUEstering.clusterer(*(parameters[k] for k in ("dc", "rhoc", "do", "dm")))
    c.choose_kernel("flat", [0.5])
    if parameters["metric"] != "euclidean":
        c.choose_metric(parameters["metric"], parameters["metric_params"])
    c.read_data(
        [
            *[np.ascontiguousarray(v, dtype=np.float32) for v in points.T],
            np.ascontiguousarray(energy, dtype=np.float32),
        ]
    )
    c.run_clue(backend="cpu serial")
    labels = np.asarray(c.cluster_ids, dtype=np.int64).copy()
    if labels.shape != (len(points),):
        raise ValueError("Native CLUE label alignment failure")
    return labels


def default_grid(raw):
    # Exactly 17 predeclared candidates per route, matching the old threshold count.
    radii = (
        [0.3, 0.5, 0.8, 1.05, 1.5, 2.0, 3.0, 5.0]
        if raw
        else [0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 0.8]
    )
    grid = [
        dict(
            dc=d,
            rhoc=r,
            do=7 * d,
            dm=3 * d,
            metric="weighted_chebyshev" if raw else "euclidean",
            **({"metric_params": [1.0, 1.0, 0.1043]} if raw else {}),
        )
        for d in radii
        for r in (0.5, 2.0)
    ]
    grid.append(
        dict(
            dc=1.0517 if raw else 0.15,
            rhoc=2.2232 if raw else 1.0,
            do=7.5475 if raw else 1.0,
            dm=3.0353 if raw else 0.45,
            metric="weighted_chebyshev" if raw else "euclidean",
            **({"metric_params": [1.0, 1.0, 0.1043]} if raw else {}),
        )
    )
    return grid


def validate_grid(grid):
    if not grid:
        raise ValueError("Empty CLUE search")
    for p in grid:
        if set(p) - {"dc", "rhoc", "do", "dm", "metric", "metric_params"}:
            raise ValueError("Unexpected CLUE parameter")
        if any(not np.isfinite(p[k]) or p[k] <= 0 for k in ("dc", "rhoc", "do", "dm")):
            raise ValueError("CLUE distances/density must be finite and positive")
        if p["metric"] not in ("euclidean", "weighted_chebyshev"):
            raise ValueError("Unsupported metric")
        if p["metric"] == "weighted_chebyshev" and (
            len(p["metric_params"]) != 3
            or any(not np.isfinite(v) or v <= 0 for v in p["metric_params"])
        ):
            raise ValueError("Invalid XYZ metric weights")


def tune_clue(events, points, grid, cluster=native_clue):
    from shared_metrics import partition_scores

    validate_grid(grid)
    sweep = []
    for index, parameters in enumerate(grid):
        aris = []
        for e, z in zip(events, points, strict=True):
            ari = partition_scores(cluster(z, e.energy, parameters), e.labels)["ari"]
            if ari is not None:
                aris.append(ari)
        if not aris:
            raise ValueError("No ARI-eligible calibration events")
        sweep.append(
            dict(
                candidate=index,
                mean_event_ari=float(np.mean(aris)),
                ari_events=len(aris),
            )
        )
    winner = max(sweep, key=lambda r: (r["mean_event_ari"], -r["candidate"]))[
        "candidate"
    ]
    return grid[winner], sweep


@torch.inference_mode()
def embeddings(model, events, batch, device):
    result = []
    model.eval()
    for ids in batch_indices(np.arange(len(events)), batch):
        chosen = [events[i] for i in ids]
        x, _, pad = collate(chosen, device)
        z = model(x, pad).float().cpu().numpy()
        result.extend(v[: len(e.labels)].copy() for v, e in zip(z, chosen))
    return result


def export_route(
    output,
    name,
    events,
    entries,
    raw,
    points,
    labels,
    config,
    parameters,
    timing,
    additional_labels=None,
):
    """Every full validation event; NPZ shards avoid a new giant in-memory bundle."""
    from shared_metrics import (
        cosine_scores,
        event_metrics,
        fragmentation,
        normalize,
        sample_pairs,
        summarize,
    )

    destination = output / name
    destination.mkdir()
    rows = []
    scores = []
    files = []
    geometry = []
    fragments = []
    merges = []
    ec = EvalConfig(**config["evaluation"])
    for i, (e, entry, z, p, reco) in enumerate(
        zip(events, entries, raw, points, labels, strict=True)
    ):
        if len(z) != len(e.labels) or not np.isfinite(z).all():
            raise ValueError("Invalid export embeddings")
        positive, negative = sample_pairs(
            e.labels,
            ec.pairs_per_class,
            stable_seed("cosine-auc-v1", config["train"]["seed"], e.event_id),
        )
        unit = normalize(z)
        pair_scores = (cosine_scores(unit, positive), cosine_scores(unit, negative))
        scores.append(pair_scores)
        row = dict(
            run=e.event_id[0],
            luminosityBlock=e.event_id[1],
            event=e.event_id[2],
            file=entry["file"],
            line_index=entry["line_index"],
            original_lcs=e.original_nodes,
            truth_showers_before_cap=e.original_truth_showers,
        )
        row.update(
            event_metrics(
                reco, e.labels, e.energy, ec.truth_overlap_cut, ec.reco_overlap_cut
            )
        )
        row["unassigned_lcs"] = int((reco < 0).sum())
        row["unassigned_energy"] = float(e.energy[reco < 0].sum())
        rows.append(row)
        path = destination / f"event_{i:05d}.npz"
        np.savez_compressed(
            path,
            **(
                {}
                if additional_labels is None
                else {"average_linkage_reco": additional_labels[i]}
            ),
            physical_xyz=getattr(e, "physical_xyz", e.features[:, :3] * 300.0),
            **{"gen_" + k: v for k, v in getattr(e, "generator", {}).items()},
            raw=z,
            unit=unit,
            clustering_points=p,
            features=e.features,
            energy=e.energy,
            truth=e.labels,
            reco=reco,
            selected_indices=np.asarray(entry["selected_indices"]),
            event_id=np.asarray(e.event_id),
            positive_pairs=positive,
            negative_pairs=negative,
            positive_cosine=pair_scores[0],
            negative_cosine=pair_scores[1],
        )
        files.append(dict(file=path.name, sha256=sha256(path), entry=entry))
        for space, values in [
            ("physical_xyz", getattr(e, "physical_xyz", e.features[:, :3] * 300.0)),
            ("representation_raw", z),
            ("representation_unit", unit),
        ]:
            for grouping, y in [("truth", e.labels), ("reco", reco)]:
                groups, summary = cluster_geometry(
                    values, y, e.energy, weighting="energy"
                )
                geometry.append(
                    dict(event_index=i, space=space, grouping=grouping, **summary)
                )
        truth_frag, reco_merge = fragmentation(e.labels, reco, e.energy)
        fragments.extend(dict(event_index=i, **r) for r in truth_frag)
        merges.extend(dict(event_index=i, **r) for r in reco_merge)
    write_csv(destination / "events.csv", rows)
    write_csv(destination / "geometry.csv", geometry)
    if fragments:
        write_csv(destination / "fragmentation.csv", fragments)
    if merges:
        write_csv(destination / "merges.csv", merges)
    summary = summarize(rows, scores)
    if name == "pure_clue":
        summary["cosine_roc_auc"] = None  # origin-angle is not learned separation
    grouped = []
    for n in sorted({e.original_truth_showers for e in events}):
        ids = [i for i, e in enumerate(events) if e.original_truth_showers == n]
        group = dict(
            truth_showers_before_cap=n,
            **summarize([rows[i] for i in ids], [scores[i] for i in ids]),
        )
        if name == "pure_clue":
            group["cosine_roc_auc"] = None
        grouped.append(group)
    write_csv(destination / "by_truth_multiplicity.csv", grouped)
    write_json(
        destination / "EXPORT.json",
        clean_json(
            dict(
                schema=1,
                model=name,
                parameters=parameters,
                metrics=summary,
                timing=timing,
                files=files,
                split="val",
                lc_cap=0,
                scope="development validation; checkpoint/parameter selection sees validation; not held-out test",
                latent_space=name != "pure_clue",
                auc_definition="sampled cosine representation score; pure CLUE primary AUC undefined",
            )
        ),
    )
    return dict(model=name, **summary)


def check_archived_replay(events, raw, labels, config, expected):
    ec = EvalConfig(**config["evaluation"])
    rows = []
    scores = []
    for e, z, reco in zip(events, raw, labels, strict=True):
        rows.append(
            frozen_metrics.event_metrics(
                reco, e.labels, e.energy, ec.truth_overlap_cut, ec.reco_overlap_cut
            )
        )
        pos, neg = frozen_metrics.sample_pairs(
            e.labels,
            ec.pairs_per_class,
            stable_seed("cosine-auc-v1", config["train"]["seed"], e.event_id),
        )
        unit = frozen_metrics.normalize(z)
        scores.append(
            (
                frozen_metrics.cosine_scores(unit, pos),
                frozen_metrics.cosine_scores(unit, neg),
            )
        )
    actual = frozen_metrics.summarize(rows, scores)
    keys = [
        "events",
        "selected_lcs",
        "truth_showers",
        "reco_labelled",
        "matched_showers",
        "mean_event_ari",
        "matching_efficiency",
        "matching_purity",
        "cosine_roc_auc",
    ]
    mismatches = {
        k: dict(expected=expected[k], observed=actual[k])
        for k in keys
        if (actual[k] is None) != (expected[k] is None)
        or (
            actual[k] is not None
            and not np.isclose(actual[k], expected[k], rtol=0.0, atol=1e-7)
        )
    }
    return dict(
        status="match" if not mismatches else "mismatch",
        atol=1e-7,
        mismatches=mismatches,
        metrics=actual,
    )


class RecipeRun(TrainingRun):
    def __init__(self, *args, loss_spec, **kwargs):
        self.loss_spec = loss_spec
        super().__init__(*args, **kwargs)
        self.loss_fn = self.model.losses.build_loss({**loss_spec, "purity_floor": 1.0})

    def batch_loss(self, batch):
        x, y, pad = collate(batch, self.device)
        z = self.model(x, pad)
        losses = []
        for i, e in enumerate(batch):
            known = y[i] >= 0
            if not known.any():
                losses.append(z[i].sum() * 0)
                continue
            energy = torch.from_numpy(e.energy).to(self.device)[known[: len(e.energy)]]
            labels = y[i][known]
            data = SimpleNamespace(
                y=labels,
                energy=energy,
                frac=torch.ones_like(energy),
                batch=torch.zeros_like(labels),
            )
            losses.append(self.loss_fn(z[i][known], data))
        return torch.stack(losses).mean()


def preflight(args, config):
    # Import before reading any detector payload or creating a scientific output.
    from importlib.metadata import version

    import CLUEstering

    if version("CLUEstering") != "2.14.0" or "cpu serial" not in CLUEstering.backends:
        raise ValueError("Require CLUEstering 2.14.0 cpu serial")
    if args.command == "max":
        # Version compatibility is explicit; reference() also checks original versions.
        from max_geo_adapter import upstream_modules

        upstream_modules(args.caloembed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")


def run(args):
    from shared_metrics import normalize, scoring_provenance

    source, config, manifest, digest = reference(args.source_run)
    if getattr(args, "pilot_only", False) and args.command not in TRAINED_COMMANDS:
        raise ValueError("Resource pilot is for trained routes only")
    if args.command in ("spatial", "eta_phi") and (
        getattr(args, "variant", "matched") != "matched"
    ):
        raise ValueError("Only Max has a recipe variant")
    preflight(args, config)
    if getattr(args, "eval_outputs", False):
        from eval_outputs import check_plot_dependencies

        check_plot_dependencies()
    if args.output.exists():
        raise FileExistsError("Choose a NEW output")
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    partitions = ("train", "val") if args.command in TRAINED_COMMANDS else ("val",)
    events = scan_frozen(
        source, config, manifest, args.data_dir, partitions, lambda: None
    )
    attach_physical(args.data_dir, manifest["events"]["val"], events["val"])
    args.output.mkdir(parents=True)
    shutil.copy2(source / "manifest.json.gz", args.output / "manifest.json.gz")
    provenance = dict(
        schema=1,
        status="started",
        reference_run=str(source),
        reference_manifest_sha256=digest,
        reference_config_sha256=sha256(source / "config.json"),
        reference_config=config,
        command=args.command,
        variant=getattr(args, "variant", None) if args.command == "max" else None,
        test_records_opened=False,
        scoring=scoring_provenance(
            EvalConfig(**config["evaluation"]).truth_overlap_cut,
            EvalConfig(**config["evaluation"]).reco_overlap_cut,
        ),
        sources={p.name: sha256(p) for p in (ROOT / "src").glob("*.py")},
        upstream_commit=PIN if args.command == "max" else None,
        upstream_sources={
            str(p.relative_to(args.caloembed)): sha256(p)
            for p in [
                args.caloembed / "training/src/models/geo_transformer.py",
                args.caloembed / "training/src/losses/margin.py",
                args.caloembed / "training/configs/geo_transformer.yaml",
            ]
        }
        if args.command == "max"
        else None,
        compatibility="Only PyG to_dense_batch import replaced by torch-only equivalent; RMSNorm fallback on torch2.1",
        selection="full frozen validation; tune on all validation as in historical reference",
        truth="hard GEN labels; unknown labels excluded from supervised loss; original LC E for density",
    )
    write_json(args.output / "RUN.json", provenance)
    ec = EvalConfig(**config["evaluation"])
    batch = config["train"]["microbatch_size"]
    if args.command in TRAINED_COMMANDS:
        torch.manual_seed(config["train"]["seed"])
        spec = None
        tc = TrainConfig(**config["train"])
        loss_spec = None
        if args.command == "max" and args.variant == "recipe":
            import yaml

            recipe = yaml.safe_load(
                (args.caloembed / "training/configs/geo_transformer.yaml").read_text()
            )
            spec = {**recipe["model"], "in_dim": len(recipe["data"]["features"])}
            loss_spec = recipe["loss"]
            # Original-style architecture/loss/AdamW; common 100-epoch budget/cohort,
            # batch 8, FP32 and checkpoint selection retained for practical comparison.
            tc = TrainConfig(
                **{
                    **config["train"],
                    "lr": recipe["optim"]["lr"],
                    "weight_decay": recipe["optim"]["weight_decay"],
                    "warmup": recipe["optim"]["warmup_fraction"],
                }
            )
        input_names = None
        if args.command == "spatial":
            spatial = SpatialConfig(
                out_dim=getattr(args, "out_dim", SpatialConfig.out_dim),
                dropout=getattr(args, "spatial_dropout", SpatialConfig.dropout),
            )
            model = SpatialTransformer(spatial).to(device)
            model_spec = asdict(spatial)
            mc = ModelConfig(
                kind="spatial_transformer",
                width=spatial.d_model,
                layers=spatial.n_layers,
                heads=spatial.n_heads,
                output_dim=spatial.out_dim,
                dropout=spatial.dropout,
            )
        elif args.command == "eta_phi":
            inputs = getattr(args, "inputs", "eta-phi")
            bias = getattr(args, "bias", None) or (
                "eta-phi" if getattr(args, "geometry_bias", True) else "none"
            )
            mc = replace(
                ModelConfig(**config["models"]["transformer"]),
                geometry_bias=bias != "none",
            )
            model = EtaPhiTransformer(mc, inputs, bias).to(device)
            model_spec = {**asdict(mc), "inputs": inputs, "bias": bias}
            input_names = list(INPUT_SETS[inputs])
            mc = replace(mc, kind="eta_phi_transformer")
        else:
            model = MaxEncoder(args.caloembed, args.variant, spec).to(device)
            model_spec = model.spec
            mc = ModelConfig(
                kind="max_geo_transformer", layers=model.spec["num_layers"], dropout=0.0
            )
        total = update_boundaries(events["train"], tc, tc.epochs)[-1]
        cls = TrainingRun if loss_spec is None else RecipeRun
        kw = {} if loss_spec is None else {"loss_spec": loss_spec}
        runner = cls(model, mc, tc, args.output / mc.kind, digest, device, total, **kw)
        if args.variant == "recipe":
            # Upstream betas differ; retain benchmark's decay grouping/scheduler.
            for group in runner.optimizer.param_groups:
                group["betas"] = tuple(recipe["optim"]["betas"])
        provenance.update(
            model_spec=model_spec,
            train=asdict(tc),
            loss=loss_spec or config["loss"],
            features=input_names
            if input_names is not None
            else "benchmark four features"
            if args.variant == "matched"
            else recipe["data"]["features"],
            recipe_limits="hard GEN/energy-only adaptation; common 100 epochs, batch8 FP32; not original-dataset reproduction"
            if args.command == "max"
            else None,
        )
        write_json(args.output / "RUN.json", provenance)
        if getattr(args, "pilot_only", False):
            hardest = sorted(
                events["train"], key=lambda e: len(e.features), reverse=True
            )[: tc.batch_size]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            loss = runner.update_batch(hardest)
            write_json(
                args.output / "PILOT.json",
                dict(
                    status="pilot_complete",
                    loss=loss,
                    seconds=perf_counter() - start,
                    event_ids=[list(e.event_id) for e in hardest],
                    lc_counts=[len(e.features) for e in hardest],
                    microbatch=tc.microbatch,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                    scope="one worst-size-batch update; not scientific completion or runtime forecast",
                ),
            )
            provenance["status"] = "pilot_complete"
            write_json(args.output / "RUN.json", provenance)
            return
        for epoch in range(1, tc.epochs + 1):
            runner.train_epoch(
                epoch,
                epoch_order(len(events["train"]), tc.seed, epoch),
                events["train"],
                events["val"],
                lambda: None,
            )
        state = torch.load(
            runner.output / "best.pt", map_location=device, weights_only=True
        )
        model.load_state_dict(state["model"])
        model.eval()
        provenance["checkpoint_sha256"] = sha256(runner.output / "best.pt")
        name = dict(
            max="max_geo_" + args.variant,
            spatial="spatial_infonce",
            eta_phi="eta_phi_infonce",
        )[args.command]
        # Same average-linkage scorer for model-only architecture control.
        inferred = infer_events(
            {name: model}, events["val"], batch, device, False, lambda: None
        )
        cutoff, sweep = tune_threshold(events["val"], inferred[name], ec, lambda: None)
        write_csv(args.output / "average_linkage_sweep.csv", sweep)
        overall, groups = score_partition(
            "val",
            manifest["events"]["val"],
            events["val"],
            inferred,
            {name: cutoff},
            ec,
            config["train"]["seed"],
            args.output,
            lambda: None,
        )
        write_json(
            args.output / "average_linkage.json",
            dict(metrics=overall, by_multiplicity=groups, threshold=cutoff),
        )
        average_labels = [
            cut_tree(tree, len(e.labels), cutoff, ec.min_cluster_size)
            for e, (_, tree) in zip(events["val"], inferred[name], strict=True)
        ]
        del inferred
        start = perf_counter()
        raw = embeddings(model, events["val"], batch, device)
        representation_seconds = perf_counter() - start
        points = [normalize(z) for z in raw] if args.variant == "matched" else raw
    else:
        name = "pure_clue"
        raw = [e.physical_xyz for e in events["val"]]
        average_labels = None
        points = raw
        representation_seconds = 0.0
    grid = (
        json.loads(args.grid.read_text())
        if args.grid
        else default_grid(args.command == "pure")
    )
    if (
        args.command == "pure"
        and args.common_controls
        and len(grid) != len(default_grid(False))
    ):
        raise ValueError(
            "Common controls require the same 17-candidate budget as raw CLUE"
        )
    start = perf_counter()
    parameters, sweep = tune_clue(events["val"], points, grid)
    tuning_seconds = perf_counter() - start
    write_csv(args.output / "clue_sweep.csv", sweep)
    # Freeze before exporting/scoring. No failed events are omitted.
    write_json(
        args.output / "FROZEN_CLUE.json",
        dict(
            parameters=parameters,
            grid=grid,
            reference_manifest_sha256=digest,
            tie_break="first predeclared candidate",
            frozen_on="all validation",
        ),
    )
    start = perf_counter()
    labels = [
        native_clue(z, e.energy, parameters)
        for e, z in zip(events["val"], points, strict=True)
    ]
    clustering_seconds = perf_counter() - start
    provenance["clue_coordinate_space"] = (
        "physical XYZ cm"
        if args.command == "pure"
        else ("unit sphere" if args.variant == "matched" else "raw Euclidean embedding")
    )
    summaries = [
        export_route(
            args.output,
            name,
            events["val"],
            manifest["events"]["val"],
            raw,
            points,
            labels,
            config,
            parameters,
            dict(
                inference_seconds=representation_seconds,
                calibration_seconds=tuning_seconds,
                clustering_seconds=clustering_seconds,
            ),
            additional_labels=average_labels,
        )
    ]
    if args.command == "pure" and args.common_controls:
        # Existing weights only; never retrain or change archived result files.
        for kind in ("transformer", "edgeconv"):
            model, state = load_model(
                source / kind / "best.pt", kind, digest, config, device
            )
            start = perf_counter()
            z = embeddings(model, events["val"], batch, device)
            seconds = perf_counter() - start
            p = [normalize(v) for v in z]
            start = perf_counter()
            params, sw = tune_clue(events["val"], p, default_grid(False))
            calibration_seconds = perf_counter() - start
            write_csv(args.output / f"{kind}_clue_sweep.csv", sw)
            start = perf_counter()
            r = [
                native_clue(v, e.energy, params)
                for v, e in zip(p, events["val"], strict=True)
            ]
            control_clustering_seconds = perf_counter() - start
            saved = json.loads((source / "evaluation/summary.json").read_text())
            cutoff = saved["selected_thresholds"][kind]
            avg = [
                cut_tree(
                    build_linkage(frozen_metrics.normalize(v)),
                    len(e.labels),
                    cutoff,
                    ec.min_cluster_size,
                )
                for v, e in zip(z, events["val"], strict=True)
            ]
            expected = next(
                row
                for row in saved["metrics"]
                if row["split"] == "val" and row["model"] == kind
            )
            replay = check_archived_replay(events["val"], z, avg, config, expected)
            write_json(args.output / f"{kind}_historical_replay.json", replay)
            if replay["status"] != "match":
                raise ValueError(
                    f"{kind} saved-weight average-linkage replay differs from historical metrics; inspect replay report"
                )
            summaries.append(
                export_route(
                    args.output,
                    kind + "_clue",
                    events["val"],
                    manifest["events"]["val"],
                    z,
                    p,
                    r,
                    config,
                    params,
                    dict(
                        inference_seconds=seconds,
                        calibration_seconds=calibration_seconds,
                        clustering_seconds=control_clustering_seconds,
                        checkpoint_sha256=sha256(source / kind / "best.pt"),
                    ),
                    additional_labels=avg,
                )
            )
    write_csv(args.output / "comparison.csv", summaries)
    # Pin small companion artifacts and all checkpoints. NPZ hashes live in EXPORT.json.
    provenance["artifacts"] = {
        str(p.relative_to(args.output)): sha256(p)
        for p in args.output.rglob("*")
        if p.is_file() and p.name != "RUN.json" and p.suffix != ".npz"
    }
    provenance.update(
        status="complete",
        validation_events=len(events["val"]),
        routes=[r["model"] for r in summaries],
    )
    write_json(args.output / "RUN.json", provenance)
    if getattr(args, "eval_outputs", False):
        # Derived from the exported shards after completion; not part of the pinned artifacts.
        from eval_outputs import write_eval_outputs

        write_eval_outputs(args.output)


def main(command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if command is None:
        parser.add_argument("command", choices=["pure", *TRAINED_COMMANDS])
    for flag in ("source-run", "data-dir", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu" if command == "pure" else "cuda",
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="Trained routes only: one update on the largest 8 training events; no scientific result",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        help="Predeclared JSON CLUE candidate list; never tune using test",
    )
    parser.add_argument(
        "--common-controls",
        action="store_true",
        help="Also score archived Transformer/EdgeConv + CLUE; needs best.pt files",
    )
    parser.add_argument("--caloembed", type=Path)
    parser.add_argument("--variant", choices=["matched", "recipe"], default="matched")
    parser.add_argument(
        "--out-dim",
        type=int,
        default=SpatialConfig.out_dim,
        help="SpatialTransformer only: latent dimensions",
    )
    parser.add_argument(
        "--spatial-dropout",
        type=float,
        default=SpatialConfig.dropout,
        help="SpatialTransformer only: encoder dropout",
    )
    parser.add_argument(
        "--no-geometry-bias",
        dest="geometry_bias",
        action="store_false",
        help="Eta-phi Transformer only: same as --bias none",
    )
    parser.add_argument(
        "--inputs",
        choices=tuple(INPUT_SETS),
        default="eta-phi",
        help="Eta-phi Transformer only: per-LC inputs (benchmark = x, y, z, log1p(E))",
    )
    parser.add_argument(
        "--bias",
        choices=BIAS_KINDS,
        default=None,
        help="Eta-phi Transformer only: pairwise attention bias (default eta-phi)",
    )
    parser.add_argument(
        "--no-eval-outputs",
        dest="eval_outputs",
        action="store_false",
        help="Skip the multiplicity-stratified metrics and plots written under eval_outputs/",
    )
    args = parser.parse_args()
    if command:
        args.command = command
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    if args.command == "max" and args.caloembed is None:
        parser.error("--caloembed is required for Max")
    if args.command in ("spatial", "eta_phi") and args.variant != "matched":
        parser.error("--variant applies to Max only")
    if not args.geometry_bias and args.bias not in (None, "none"):
        parser.error("--no-geometry-bias conflicts with --bias " + args.bias)
    if args.out_dim < 1:
        parser.error("out-dim must be positive")
    run(args)
