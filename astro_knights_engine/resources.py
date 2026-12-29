"""Resolve bundled data/ and schemas/ assets independent of working directory."""

from __future__ import annotations

from importlib import resources as importlib_resources
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_DIR.parent


def resolve_resource_path(subdir: str, filename: str) -> Path:
    """Return a filesystem path to a bundled JSON asset.

    Works across:
    - Wheel / site-packages installs (``astro_knights_engine/<subdir>/<filename>``)
    - Editable installs with ``package-dir`` mappings (``importlib.resources``)
    - Direct source checkouts without installation (``<repo>/<subdir>/<filename>``)
    """
    packaged = _PACKAGE_DIR / subdir / filename
    if packaged.is_file():
        return packaged

    try:
        resource = importlib_resources.files(f"astro_knights_engine.{subdir}").joinpath(filename)
        candidate = Path(str(resource))
        if candidate.is_file():
            return candidate
    except (ModuleNotFoundError, FileNotFoundError, TypeError, ValueError):
        pass

    repo_local = _REPO_ROOT / subdir / filename
    if repo_local.is_file():
        return repo_local

    return packaged


def read_resource_text(subdir: str, filename: str) -> str:
    """Read UTF-8 text from a bundled asset, with ``importlib.resources`` fallback."""
    path = resolve_resource_path(subdir, filename)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return importlib_resources.files(f"astro_knights_engine.{subdir}").joinpath(filename).read_text(encoding="utf-8")
