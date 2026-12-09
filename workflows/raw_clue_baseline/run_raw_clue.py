"""Instrument CaloEmbed's existing runner; it owns clustering and all primary metrics."""

import argparse
import json
import platform
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from hgcal.data.contract import Event
from hgcal.data.manifest import SelectionManifest, build_split_manifest, sha256_file
from hgcal.metrics import METRICS_VERSION
from hgcal.metrics.caloembed import compute_efficiency, compute_purity

from .caloembed_adapter import PIN, compatible_clue, git, load
from .event_display import draw
from .hdf5_schema import associations, require, validate_file
from .prediction_store import PredictionStore, record_from_event

ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING = (
    "CaloEmbed raw xyz [cm]; original LC energy [GeV]; all compact HDF5 LC rows"
)


def source_files():
    return [
        ROOT / "run.py",
        ROOT / "hgcal/__init__.py",
        *sorted((ROOT / "workflows/raw_clue_baseline").glob("*.py")),
        *sorted((ROOT / "hgcal/data").glob("*.py")),
        *sorted((ROOT / "hgcal/metrics").glob("*.py")),
    ]


@contextmanager
def shared_scoring(pipeline):
    with (
        patch.object(pipeline, "compute_purity", compute_purity),
        patch.object(pipeline, "compute_efficiency", compute_efficiency),
    ):
        yield


def scoring_protocol(config):
    metrics = config.get("metrics", {})
    return dict(
        implementation="hgcal.metrics.caloembed",
        metrics_version=METRICS_VERSION,
        reference_commit=PIN,
        min_lc=metrics.get("min_lc", 3),
        purity_threshold=metrics.get("purity_threshold", 0.2),
        efficiency_threshold=metrics.get("efficiency_threshold", 0.5),
        truth="argmax-CP; full LC energy",
        purity_overlap="squared LC energy",
        purity_comparison="strict-less-than",
        efficiency_comparison="greater-or-equal",
        efficiency_denominator="all retained LC energy of each CP",
        efficiency_aggregation="all qualifying reco objects pointing to CP",
        cp_population="full source CP list",
        ari="not computed by primary pipeline",
    )


def identity(event, file_hash):
    """Bridge EventData to the existing identity contract without transforming inputs.

    (0,0,event_idx) is a positional placeholder, NOT a CMS run/lumi/event ID.
    The file hash + filename + ordinal identify the input; ROOT IDs are absent.
    """
    key = f"{event.file_name}#{event.event_idx}@0/0/{event.event_idx}"
    return Event(
        event.coords,
        event.weights,
        event.lc_cp_idx,
        (0, 0, event.event_idx),
        meta={"event_key": key, "source_sha256": file_hash},
    )


def compare_tables(output, reference):
    """Exact same-event metric comparison; measured runtime is deliberately excluded."""
    report = {}
    for name in ("objects", "efficiency", "events"):
        a, b = (pd.read_parquet(p / f"{name}.parquet") for p in (output, reference))
        cols = [c for c in b.columns if c != "clue_ms"]
        pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
        report[name] = {"rows": len(b), "exact_match": True}
    return report


def run(args):
    """Validate/freeze inputs, invoke upstream, save replay records and provenance.

    Successful output has reproducibility.json with status=complete. Exceptions,
    skipped events, invalid labels or reference disagreements abort the run.
    """
    pipeline = load(args.caloembed)
    from caloembed.data.loader import iter_hdf5_events

    data, out = Path(args.data).resolve(), Path(args.output).resolve()
    require(not out.exists() or not any(out.iterdir()), f"output must be empty: {out}")
    files = sorted([*data.glob("*.h5"), *data.glob("*.hdf5")])
    require(files, f"no HDF5 files found in {data}")
    require(
        len({p.stem for p in files}) == len(files),
        "duplicate file stems: ambiguous upstream event identities",
    )
    if args.max_files > 0:
        files = files[: args.max_files]
    selected, remaining = [], args.max_events
    for path in files:
        counts = validate_file(path, synthetic=args.synthetic)
        selected.append(path)
        if remaining > 0:
            remaining -= min(remaining, len(counts))
            if remaining == 0:
                break
    split = build_split_manifest(
        data,
        {"evaluation": selected},
        "sorted filenames, first max_events; no tuning",
        0,
    )
    split.preprocessing_id = PREPROCESSING
    hashes = {Path(f["path"]).stem: f["sha256"] for f in split.files["evaluation"]}
    selection = SelectionManifest("evaluation", max_nodes=0, seed=0)
    selection.policy = "all compact HDF5 LC rows in source order; no subsampling"

    def source_events():
        count = 0
        for path in selected:
            for ev in iter_hdf5_events(path):
                if args.max_events > 0 and count >= args.max_events:
                    return
                yield ev
                count += 1

    for ev in source_events():
        selection.add(identity(ev, hashes[ev.file_name]))
    require(selection.entries, "no events selected")
    out.mkdir(parents=True, exist_ok=True)
    split.write(out / "files.json")
    selection.write(out / "selection.jsonl")
    config = yaml.safe_load((Path(args.caloembed) / "configs/raw.yaml").read_text())
    config["data"].update(
        dir=str(data), max_events=args.max_events, max_files=args.max_files
    )
    config["clustering"]["backend"] = args.backend
    config["output"]["dir"] = str(out)
    config_path = out / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    kind = (
        "SYNTHETIC correctness fixture"
        if args.synthetic
        else "REAL candidate HGCAL HDF5; production provenance requires confirmation"
    )
    print(f"DATA: {kind}")
    store = PredictionStore.create(
        out / "predictions",
        model_id="raw_coordinates",
        objective_id="none",
        readout_id="established_CLUEstering",
        split="evaluation",
        data_source=kind,
        readout_parameters=config["clustering"],
        coordinate_normalization="none; raw cm",
        preprocessing_id=PREPROCESSING,
        selection_manifest_digest=selection.digest(),
        provenance={"caloembed_commit": PIN},
        extra={
            "primary_metrics": "hgcal CaloEmbed-equivalent recipe; argmax-CP/full LC energy"
        },
        scoring_protocol=scoring_protocol(config),
    )
    (out / "truth").mkdir()
    current = {}
    original_run = pipeline.run_clue
    path_by_stem = {p.stem: p for p in selected}
    captured = 0

    def frozen_events(**unused):
        for ev in source_events():
            current["event"] = ev
            current["identity"] = selection.select(identity(ev, hashes[ev.file_name]))
            yield ev

    def capture(*a, **kw):
        nonlocal captured
        result = original_run(*a, **kw)
        ev, event = current["event"], current["identity"]
        labels = np.asarray(result.cluster_ids)
        require(
            labels.shape == (event.n,)
            and labels.dtype.kind in "iu"
            and (labels >= -1).all(),
            "invalid reconstruction label/LC identities",
        )
        ordinal = captured
        truth = associations(path_by_stem[ev.file_name], ev.event_idx)
        np.savez_compressed(
            out / "truth" / f"event_{ordinal:05d}.npz",
            **truth,
            cp_energies=ev.cp_energies,
            cp_pdg_ids=ev.cp_pdg_ids,
        )
        store.add(
            record_from_event(
                event,
                "evaluation",
                labels=labels,
                embedding=ev.coords,
                timing={"clue_ms": result.elapsed_ms},
                readout_parameters=config["clustering"],
            )
        )
        captured += 1
        # Include a shared-LC display even if it appears after the first event.
        if ordinal == 0 or (truth["argmax_fraction"] < 1 - 1e-6).any():
            if ordinal < args.displays:
                draw(
                    ev,
                    labels,
                    truth,
                    out / f"event_{ordinal:05d}.png",
                    f"{kind}\n{event.meta['event_key']}",
                )
        return result

    with (
        compatible_clue(),
        shared_scoring(pipeline),
        patch.object(pipeline, "iter_hdf5_dir", frozen_events),
        patch.object(pipeline, "run_clue", capture),
    ):
        pipeline.main(["--config", str(config_path)])
    store.close()
    require(
        len(store) == len(selection.entries),
        "upstream skipped events; refusing a successful baseline",
    )
    summary = json.loads((out / "summary.json").read_text())
    summary["scoring_protocol"] = scoring_protocol(config)
    require(
        summary["setup"]["n_events"] == len(store),
        "metric/prediction event counts disagree",
    )
    summary["baseline"] = {
        "data_kind": kind,
        "selection_digest": selection.digest(),
        "truth": "argmax-CP; full LC energy; LC-level proxies, not official CMSSW scores",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    comparison = None
    if args.verify_reference:
        reference = out / "upstream_reference"
        records = iter(store)

        def reference_run(*a, **kw):
            result, record = original_run(*a, **kw), next(records)
            require(
                record.event_key == current["identity"].meta["event_key"],
                "reference event identities differ",
            )
            require(
                np.array_equal(result.cluster_ids, record.labels),
                "reference LC labels differ",
            )
            return result

        with (
            compatible_clue(),
            patch.object(pipeline, "iter_hdf5_dir", frozen_events),
            patch.object(pipeline, "run_clue", reference_run),
        ):
            pipeline.main(["--config", str(config_path), "--output", str(reference)])
        comparison = compare_tables(out, reference)
        reference_summary = json.loads((reference / "summary.json").read_text())
        require(
            reference_summary["setup"]["n_events"] == len(store),
            "reference skipped events",
        )
        reference_summary["baseline"] = summary["baseline"]
        (reference / "summary.json").write_text(
            json.dumps(reference_summary, indent=2) + "\n"
        )
        (out / "reference_comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n"
        )
    # Attach full input identities to every upstream table, preserving its rows/metrics.
    keymap = {
        (ev.file_name, ev.event_idx): identity(ev, hashes[ev.file_name]).meta[
            "event_key"
        ]
        for ev in source_events()
    }
    for name in ("objects", "efficiency", "events"):
        p = out / f"{name}.parquet"
        frame = pd.read_parquet(p)
        frame["event_key"] = [
            keymap[(f, i)]
            for f, i in zip(frame.get("file_name", []), frame.get("event_idx", []))
        ]
        frame["source_sha256"] = [hashes[f] for f in frame.get("file_name", [])]
        frame["data_kind"] = kind
        frame.to_parquet(p, index=False)
    split.verify(data)  # Detect source changes during execution.
    source_paths = source_files()
    import CLUEstering

    native = Path(CLUEstering.__file__).parent / "lib"
    manifest = {
        "status": "complete",
        "data_kind": kind,
        "n_events": len(store),
        "event_identity": "HDF5 filename+ordinal and source SHA256; CMS run/lumi/event and original ROOT LC indices unavailable",
        "selection_digest": selection.digest(),
        "scoring_protocol": scoring_protocol(config),
        "code_commit": git(ROOT, "rev-parse", "HEAD"),
        "code_dirty": bool(git(ROOT, "status", "--porcelain")),
        "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in source_paths},
        "caloembed_commit": PIN,
        "caloembed_checkout": str(Path(args.caloembed).resolve()),
        "config": config,
        "input_root": str(data),
        "files": split.files,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "versions": {
            p: version(p)
            for p in (
                "CLUEstering",
                "numpy",
                "h5py",
                "pandas",
                "pyarrow",
                "matplotlib",
                "PyYAML",
            )
        },
        "cluestering_native_sha256": {
            p.name: sha256_file(p) for p in native.glob("*.so")
        },
        "api_adapter": "2.14.0: omit removed ppbin/block_size; no source edits; both requested values retained in config only",
        "backend": summary["setup"]["clue"]["backend"],
        "reference_comparison": comparison,
        "noise_fake_rate": "not measurable: fully unassociated LCs were removed upstream",
        "outputs_sha256": {
            str(p.relative_to(out)): sha256_file(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    (out / "reproducibility.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"COMPLETE: {len(store)} events; {kind}; manifest: {out / 'reproducibility.json'}"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--caloembed", default=str(ROOT.parent / "external/CaloEmbed"))
    parser.add_argument("--max-events", type=int, default=100)
    parser.add_argument("--max-files", type=int, default=-1)
    parser.add_argument("--backend", default="cpu serial")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="require explicit SYNTHETIC HDF5 marker",
    )
    parser.add_argument(
        "--verify-reference",
        action="store_true",
        help="rerun upstream directly on exactly the frozen events",
    )
    parser.add_argument(
        "--displays",
        type=int,
        default=4,
        help="upper event ordinal for displays; first event always plotted",
    )
    args = parser.parse_args(argv)
    require(
        args.max_events == -1 or args.max_events > 0,
        "max-events must be -1 or positive",
    )
    require(
        args.max_files == -1 or args.max_files > 0, "max-files must be -1 or positive"
    )
    require(args.displays > 0, "displays must be positive")
    return run(args)
