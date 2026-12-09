"""Pinned upstream model; explicit matched and original-recipe-style variants."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from torch import nn

PIN = "e4eeb293a71e35a403884183c32b0d2e194581d4"


def to_dense_batch(x, batch=None):
    """PyG-equivalent subset used here: sorted nonempty event IDs, no truncation."""
    if batch is None:
        return x.unsqueeze(0), torch.ones(
            (1, len(x)), dtype=torch.bool, device=x.device
        )
    if not len(batch) or (batch[1:] < batch[:-1]).any():
        raise ValueError("Expected nonempty sorted event batch")
    counts = torch.bincount(batch)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
    slots = torch.arange(len(x), device=x.device) - offsets[batch]
    dense = x.new_zeros((len(counts), int(counts.max()), x.shape[-1]))
    mask = torch.zeros(dense.shape[:2], dtype=torch.bool, device=x.device)
    dense[batch, slots] = x
    mask[batch, slots] = True
    return dense, mask


class CompatibleRMSNorm(nn.Module):
    """FP32 RMSNorm for archived torch 2.1; no dependency/runtime upgrade."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps)
            * self.weight
        )


def upstream_modules(path):
    path = Path(path).resolve()
    git = ["git", "-C", str(path)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("CaloEmbed commit differs from pinned upstream")
    if subprocess.check_output(
        git + ["status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("CaloEmbed tracked source must be clean")
    # Namespaced imports avoid collision with benchmark src/models.py and train.py.
    name = "_hgcal_pinned_caloembed"
    root = path / "training/src"
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != root / "__init__.py":
            raise ValueError("Another upstream checkout is already imported")
    else:
        spec = importlib.util.spec_from_file_location(
            name, root / "__init__.py", submodule_search_locations=[str(root)]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    # Load only the needed upstream modules: its eager registry also imports
    # an unrelated torch_cluster EdgeConv extension. No model/loss code is copied.
    loaded = []
    for kind, module_name, decorator in [
        ("models", "geo_transformer", "register_model"),
        ("losses", "margin", "register_loss"),
    ]:
        package_name = name + "." + kind
        if package_name not in sys.modules:
            namespace = ModuleType(package_name)
            namespace.__path__ = [str(root / kind)]
            registry = {}

            def register(key, registry=registry):
                def attach(cls):
                    registry[key] = cls
                    return cls

                return attach

            def build(cfg, registry=registry):
                cfg = dict(cfg)
                return registry[cfg.pop("name")](**cfg)

            setattr(namespace, decorator, register)
            setattr(
                namespace, "build_model" if kind == "models" else "build_loss", build
            )
            sys.modules[package_name] = namespace
            spec = importlib.util.spec_from_file_location(
                package_name + "." + module_name, root / kind / (module_name + ".py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                source = (root / kind / (module_name + ".py")).read_text()
                if kind == "models":
                    # This is the ONLY source substitution: replace PyG's batching
                    # helper by the checked torch-only equivalent below. All learned
                    # architecture operations/parameters remain the pinned source.
                    old = "from torch_geometric.utils import to_dense_batch"
                    if source.count(old) != 1:
                        raise ValueError("Upstream batching import changed")
                    source = source.replace(
                        old, "from max_geo_adapter import to_dense_batch"
                    )
                exec(
                    compile(source, str(root / kind / (module_name + ".py")), "exec"),
                    module.__dict__,
                )
            except Exception:
                del sys.modules[package_name]
                del sys.modules[spec.name]
                raise
        loaded.append(sys.modules[package_name])
    return tuple(loaded)


def feature_tensor(features, variant):
    if variant == "matched":
        return features
    # Recover physical positions from the benchmark's fixed x/y/z / 300 input.
    xyz = features[..., :3] * 300.0
    rho = torch.linalg.vector_norm(xyz[..., :2], dim=-1).clamp_min(
        torch.finfo(features.dtype).eps
    )
    phi = torch.atan2(xyz[..., 1], xyz[..., 0])
    return torch.stack(
        (
            xyz[..., 0] / 100.0,
            xyz[..., 1] / 100.0,
            xyz[..., 2] / 400.0,
            features[..., 3],
            torch.asinh(xyz[..., 2] / rho),
            torch.sin(phi),
            torch.cos(phi),
        ),
        -1,
    )


class MaxEncoder(nn.Module):
    def __init__(self, upstream, variant, model_spec=None):
        super().__init__()
        models, self.losses = upstream_modules(upstream)
        self.variant = variant
        spec = model_spec or dict(
            name="geo_transformer",
            in_dim=4,
            hidden_dim=128,
            num_layers=3,
            n_heads=8,
            out_dim=3,
            geom_idx=[0, 1, 2],
            bias_hidden=32,
            bias_chunk=256,
            ffn_mult=2,
            drop_path=0.0,
        )
        self.spec = spec
        # Upstream constructs RMSNorm but does not call its name during forward.
        native = getattr(nn, "RMSNorm", None)
        try:
            if native is None:
                nn.RMSNorm = CompatibleRMSNorm
            self.network = models.build_model(spec)
        finally:
            if native is None:
                del nn.RMSNorm

    def forward(self, features, padding):
        features = feature_tensor(features, self.variant)
        valid = ~padding
        result = features.new_zeros((*padding.shape, self.spec["out_dim"]))
        if not valid.any():
            return result + next(self.parameters()).sum() * 0
        # Compact nonempty events; upstream to_dense_batch handles internal padding.
        batch = torch.arange(len(features), device=features.device)[:, None].expand_as(
            padding
        )[valid]
        _, batch = torch.unique(batch, sorted=True, return_inverse=True)
        result[valid] = self.network(SimpleNamespace(x=features[valid], batch=batch))
        return result
