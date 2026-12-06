"""Project paths. The project root is the folder that contains pyproject.toml."""
from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not locate project root (pyproject.toml)")


ROOT = project_root()
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
EXPERIMENTS = RESULTS / "experiments"
REPORTS = RESULTS  # rapports, audit et figures (ancien dossier reports/)
FIGURES = REPORTS / "figures"


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
