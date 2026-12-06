"""Run a numbered script of scripts/ from Python, as if it were called on the command line.

The entry points of src/ (data_preprocessing.py, train.py, evaluate.py, model.py) are thin wrappers:
the real work stays in scripts/ and in the pcbdet package, so there is a single implementation.
"""
from __future__ import annotations

import os
import runpy
import sys

from pcbdet.common.paths import ROOT

SCRIPTS = ROOT / "scripts"


def run_script(name: str, args: list[str] | None = None) -> None:
    """Execute scripts/<name> with the given command-line arguments, from the project root."""
    path = SCRIPTS / name
    if not path.exists():
        raise FileNotFoundError(path)
    old_argv, old_cwd = sys.argv, os.getcwd()
    sys.argv = [str(path), *(args or [])]
    os.chdir(ROOT)
    try:
        print(f"\n=== {name} {' '.join(args or [])}", flush=True)
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
