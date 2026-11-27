"""Tests for the modules added after the first platform commit: Gerber comparison, OCR, high-recall mode, PCBA anomalies.
Model-dependent tests are skipped when the model files are absent."""
import sys

import cv2
import numpy as np
import pytest

from pcbdet.common.paths import ROOT
from pcbdet.service.gerber import compare, render_gerber

sys.path.insert(0, str(ROOT / "scripts"))

GBR = """%FSLAX46Y46*%
%MOMM*%
%ADD10C,0.500000*%
%ADD11R,2.000000X1.000000*%
D10*
X0Y0D02*
X10000000Y0D01*
D11*
X5000000Y5000000D03*
M02*
"""


def test_gerber_parse_and_render():
    g = render_gerber(GBR, px_per_mm=20, margin_mm=1.0)
    area_mm2 = g.mask.astype(bool).sum() / 20 ** 2
    # trace 10 mm x 0.5 mm (+ round ends) + pad 2 x 1 mm  ->  ~ 5.2 + 2 = 7.2 mm2
    assert 6.5 < area_mm2 < 8.0
    xs = np.where(g.mask.astype(bool).any(0))[0]
    assert (xs.max() - xs.min() + 1) / 20 == pytest.approx(10.5, abs=0.15)   # trace 0..10 mm + 2 round ends of 0.25


def test_gerber_compare_synthetic_board_finds_large_defects():
    from plat_30_gerber_synthetic import make_gerber, make_photo
    rng = np.random.default_rng(7)
    gtxt, segs = make_gerber(rng)
    photo, defects = make_photo(rng, gtxt, segs, k_open=3, k_extra=3, hard=False)
    r = compare(photo, gtxt)
    assert r["status"] == "ok" and r["alignment"]["ecc"] > 0.9
    assert r["n_findings"] >= 3
    assert {f["kind"] for f in r["findings"]} <= {"missing", "extra"}


def test_ocr_reads_large_upright_and_rotated_marking():
    from pcbdet.service.ocr import MarkingReader
    rd = MarkingReader()
    if not rd.available:
        pytest.skip("OCR models absent")
    chip = np.full((200, 420, 3), 25, np.uint8)
    cv2.putText(chip, "LM358", (40, 125), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (235, 235, 235), 6, cv2.LINE_AA)
    for im in (chip, cv2.rotate(chip, cv2.ROTATE_180)):
        lines = rd.read_crop(im)
        assert any("LM358" in l["text"] for l in lines), lines


def test_ocr_too_small_ic_is_reported_not_guessed():
    from pcbdet.service.ocr import MarkingReader
    rd = MarkingReader()
    if not rd.available:
        pytest.skip("OCR models absent")
    img = np.zeros((300, 300, 3), np.uint8)
    comps = {"items": [{"id": 1, "class": "ic", "box": [10, 10, 30, 30]}]}
    r = rd(img, comps)
    assert r["items"][0]["readable"] is False and "trop petit" in r["items"][0]["reason"]


def test_high_recall_is_superset_and_cannot_worsen_verdict():
    from pcbdet.service.defects import BareDefectAnalyzer
    det = BareDefectAnalyzer()
    if not det.available:
        pytest.skip("defect model absent")
    from test_platform import fake_board
    img = fake_board(5, size=(640, 900))
    std = det(img, scale=1.0)
    hi = det(img, scale=1.0, sensitivity="high")
    assert hi["sensitivity"] == "high" and len(hi["findings"]) >= len(std["findings"])
    assert sum(not f.get("haut_rappel") for f in hi["findings"]) == len(std["findings"])
    assert all(f.get("to_confirm") for f in hi["findings"] if f.get("haut_rappel"))
    rank = {"CONFORME": 0, "À VÉRIFIER": 1, "NON CONFORME": 2}
    assert rank[hi["verdict"]["verdict"]] >= rank[std["verdict"]["verdict"]]
    if std["verdict"]["verdict"] != "NON CONFORME":
        assert hi["verdict"]["verdict"] != "NON CONFORME"


def test_pcba_unknown_product_gives_no_verdict():
    from pcbdet.service.pcba import PcbaAnomalyAnalyzer
    an = PcbaAnomalyAnalyzer()
    if not an.available:
        pytest.skip("PCBA models absent")
    from test_platform import fake_board
    r = an(fake_board(9))
    assert r["status"] == "produit inconnu"
    assert "verdict" not in r or r["verdict"] is None
