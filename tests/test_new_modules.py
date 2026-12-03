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


def test_pcba_rotated_photo_is_judged_after_alignment_on_identified_reference(tmp_path):
    """samples/07 = samples/03 rotated 12°, x0.8, darker: unknown without alignment, pcb3 anomaly with it."""
    from pcbdet.service.identify import BoardLibrary
    from pcbdet.service.pcba import PcbaAnomalyAnalyzer, needs_alignment
    an = PcbaAnomalyAnalyzer()
    if not an.available:
        pytest.skip("PCBA models absent")
    ref = cv2.imread(str(ROOT / "samples/03_pcba_pcb3_broches_tordues.jpg"))
    rot = cv2.imread(str(ROOT / "samples/07_identification_pcb3_tournee.jpg"))
    lib = BoardLibrary(tmp_path / "boards")
    lib.add(ref, "pcb3", board_type="assembled")
    b = lib.identify(rot)["identified"]
    assert b is not None and needs_alignment(b["affine_to_reference"], rot.shape[:2], lib.get(b["id"])["size"])
    assert an(rot)["status"] == "produit inconnu"
    r = an(rot, align={"affine": b["affine_to_reference"], "size": lib.get(b["id"])["size"], "board": "pcb3"})
    assert r["status"] == "ok" and r["product"] == "pcb3" and r["anomalous"]
    assert abs(r["alignment"]["rotation_deg"] - 12) < 1.0 and abs(r["alignment"]["scale"] - 1.25) < 0.05
    x1, y1, x2, y2 = r["regions"][0]["box"]                        # zone in PHOTO coordinates, on the bent pins
    assert 300 < (x1 + x2) / 2 < 760 and 420 < (y1 + y2) / 2 < 720
    assert len(r["map"]) == 64 and len(r["map"][0]) == 64


def test_needs_alignment_ignores_near_identity():
    from pcbdet.service.pcba import needs_alignment
    # same framing at another resolution (reference stored at 0.72x): no straightening
    assert not needs_alignment([[0.72, 0.0, 2.0], [0.0, 0.72, -1.0]], (1000, 1500), (1080, 720))
    assert needs_alignment([[-0.72, 0.0, 1080.0], [0.0, -0.72, 720.0]], (1000, 1500), (1080, 720))   # upside down
    assert needs_alignment([[0.5, 0.0, 270.0], [0.0, 0.5, 180.0]], (1000, 1500), (1080, 720))       # board 0.7x smaller


def test_learned_orientation_180():
    import numpy as np
    from pcbdet.service.pcba import needs_alignment, nearest_orientation, reorient
    up = [[-0.72, 0.0, 1080.0], [0.0, -0.72, 720.0]]        # photo upside down compared with the reference
    # a product photographed in both orientations (VisA pcb1): an upside-down photo is not straightened
    assert not needs_alignment(up, (1000, 1500), (1080, 720), orientation=180.0)
    assert nearest_orientation(-178.5, [0.0, 180.0]) == 180.0 and nearest_orientation(-20.0, [0.0, 180.0]) == 0.0
    # straightening into the 180 orientation keeps the board upside down: the photo centre stays at the centre
    M = reorient(up, (1080, 720), 180.0)
    assert np.allclose(M @ [750, 500, 1], [539, 359], atol=1.5)
    assert np.allclose(M[:, :2], 0.72 * np.eye(2))


def test_components_per_type_threshold():
    """A per-type counting threshold (component_detector.json "conf_per_class") filters each type with its own value;
    an explicit conf= overrides them all."""
    from pcbdet.service.components import MODEL, ComponentAnalyzer
    if not MODEL.exists():
        pytest.skip("component model absent")
    ca = ComponentAnalyzer(MODEL)
    names = ca.names
    r, c = names.index("resistor"), names.index("capacitor")
    seen = {}

    def fake_backend(tiles, conf):
        seen["conf"] = conf
        b = np.array([[10, 10, 20, 20], [30, 30, 40, 40], [50, 50, 60, 60]], float)
        return [(b, np.array([0.12, 0.30, 0.12]), np.array([r, r, c]))]
    ca._backend = fake_backend
    ca.conf, ca.conf_per_class = 0.2, {"resistor": 0.10}
    img = np.zeros((100, 100, 3), np.uint8)
    out = ca(img)
    assert seen["conf"] == pytest.approx(0.10)                     # the backend runs at the lowest threshold
    assert out["counts"] == {"resistor": 2}                         # capacitor 0.12 < 0.20 (default) is dropped
    assert ca(img, conf=0.2)["counts"] == {"resistor": 1}           # explicit threshold: one value for all types
