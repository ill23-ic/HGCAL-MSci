"""Locate the shared Python sources in checkouts and standalone releases."""

from pathlib import Path


def package_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "hgcal/metrics/__init__.py").is_file():
            return parent
    raise ImportError("Missing root hgcal package; rebuild the complete source release")


def package_sources(root):
    return {
        str(path.relative_to(root)): path
        for path in sorted((root / "hgcal").rglob("*.py"))
        if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
    }
