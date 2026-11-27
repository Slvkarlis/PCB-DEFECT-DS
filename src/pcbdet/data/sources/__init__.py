"""Readers that turn each raw dataset into a list of unified ImageRecord objects."""
from pcbdet.data.sources import deeppcb, dspcbsd, pcbdefect, pku

LOADERS = {
    "dspcbsd": dspcbsd.load,
    "pku": pku.load,
    "deeppcb": deeppcb.load,
    "pcbdefect": pcbdefect.load,
}

RAW_DIRS = {
    "dspcbsd": "data/raw/dspcbsd",
    "pku": "data/raw/pku",
    "deeppcb": "data/raw/deeppcb",
    "pcbdefect": "data/raw/pcbdefect",
}
