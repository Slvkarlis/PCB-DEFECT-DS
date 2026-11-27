"""Platform tests: identification on synthetic boards, and the API end to end (store in a temp dir)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from pcbdet.service.identify import BoardLibrary
from pcbdet.service.severity import verdict


def fake_board(seed: int, size=(900, 1200)) -> np.ndarray:
    """A synthetic 'PCB': green background, random copper tracks and pads (deterministic per seed)."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), (40, 110, 30), np.uint8)
    for _ in range(120):
        p = rng.integers(0, size[::-1], 2)
        q = p + rng.integers(-300, 300, 2)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (60, 160, 200), int(rng.integers(4, 14)))
    for _ in range(80):
        c = rng.integers(0, size[::-1], 2)
        cv2.circle(img, tuple(int(v) for v in c), int(rng.integers(6, 18)), (190, 190, 200), -1)
    return img


def test_identify_same_design_rotated_vs_other_design(tmp_path):
    lib = BoardLibrary(tmp_path / "boards")
    lib.add(fake_board(1), "Carte A", "1")
    lib.add(fake_board(2), "Carte B", "1")
    a = fake_board(1)
    M = cv2.getRotationMatrix2D((600, 450), 7, 0.8)  # rotated, smaller, shifted photo of board A
    M[:, 2] += (30, -20)
    photo = cv2.warpAffine(a, M, (1200, 900), borderValue=(20, 20, 20))
    r = lib.identify(photo)
    assert r["identified"] is not None and r["identified"]["name"] == "Carte A"
    r2 = lib.identify(fake_board(3))
    assert r2["identified"] is None


def test_verdict_levels():
    assert verdict([])["verdict"] == "CONFORME"
    assert verdict([{"severity": "mineur", "score": .9}])["verdict"] == "À VÉRIFIER"
    assert verdict([{"severity": "critique", "score": .3}])["verdict"] == "NON CONFORME"


@pytest.fixture()
def client(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "app"))
    from fastapi.testclient import TestClient
    from server import create_app

    from pcbdet.service.pipeline import Platform
    from pcbdet.service.storage import Store
    P = Platform(store=Store(tmp_path / "var"), library=BoardLibrary(tmp_path / "boards"))
    return TestClient(create_app(P))


def test_api_end_to_end(client):
    info = client.get("/api/info").json()
    assert "defects" in info["modules"]
    img = fake_board(5, (640, 640))
    ok, buf = cv2.imencode(".jpg", img)
    bom = b"Designator;Quantity\nR1-R4;4\n"
    r = client.post("/api/analyze", files={"image": ("b.jpg", buf.tobytes(), "image/jpeg"), "bom": ("bom.csv", bom, "text/csv")},
                    data={"board_type": "bare", "scale": "1", "identify": "true"})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["board_type"] == "bare"
    assert res["modules"]["identification"]["status"] == "bibliothèque vide"
    if info["modules"]["defects"]["available"]:
        assert res["modules"]["defects"]["status"] == "ok"
        assert res["verdict"]["verdict"] in ("CONFORME", "À VÉRIFIER", "NON CONFORME")
    assert res["modules"]["bom"]["overall"] == "NON VÉRIFIABLE"  # bare board: nothing to count
    iid = res["id"]
    assert client.get(f"/api/inspections/{iid}").json()["id"] == iid
    assert client.get(f"/api/inspections/{iid}/report.pdf").content[:4] == b"%PDF"
    assert client.get(f"/api/inspections/{iid}/findings.csv").status_code == 200
    assert client.get(f"/api/inspections/{iid}/annotated.jpg").status_code == 200
    a = client.post(f"/api/inspections/{iid}/ask", json={"question": "Résume l'inspection"}).json()
    assert a["observed"] and "verdict" in a["observed"][0].lower()
    assert client.get("/api/stats").json()["inspections"] == 1
    assert len(client.get("/api/inspections").json()) == 1
    assert client.get("/api/export.csv").status_code == 200
    # board library through the API, then identification of a new photo of the same board
    big = fake_board(7)
    ok, b2 = cv2.imencode(".jpg", big)
    added = client.post("/api/boards", files={"image": ("ref.jpg", b2.tobytes(), "image/jpeg")},
                        data={"name": "Carte test", "revision": "A", "board_type": "bare"}).json()
    r = client.post("/api/analyze", files={"image": ("p.jpg", b2.tobytes(), "image/jpeg")},
                    data={"board_type": "auto", "scale": "1"}).json()
    assert r["modules"]["identification"]["identified"]["id"] == added["id"]
    assert client.delete(f"/api/boards/{added['id']}").json()["deleted"]
    assert client.delete(f"/api/inspections/{iid}").json()["deleted"]
    assert client.get(f"/api/inspections/{iid}").status_code == 404
    assert client.get("/api/inspections/..%2F..%2Fetc").status_code == 404


def test_claude_provider_fake_client_and_fallback():
    import json
    from types import SimpleNamespace
    from pcbdet.service.assistant import Assistant, ClaudeProvider

    class FakeMessages:
        def __init__(self, fail=False):
            self.fail, self.kw = fail, None

        def create(self, **kw):
            self.kw = kw
            if self.fail:
                raise ConnectionError("offline")
            body = {"observed": ["Défaut n°1"], "interpretation": ["Pourrait couper la piste"], "to_verify": ["Continuité"]}
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(body))])

    insp = {"filename": "x.jpg", "image_size": [100, 100], "board_type": "bare", "verdict": {"verdict": "NON CONFORME"},
            "modules": {"defects": {"findings": [{"id": 1, "label": "piste coupée", "class": "open", "severity": "critique",
                                                   "score": 0.9, "center": [10, 10], "box": [5, 5, 15, 15]}]}}}
    ok = FakeMessages()
    a = Assistant(ClaudeProvider(SimpleNamespace(beta=SimpleNamespace(messages=ok)))).ask("défaut 1 ?", insp, b"\xff\xd8jpg")
    assert a["observed"] == ["Défaut n°1"] and a["provider"].startswith("Claude")
    assert ok.kw["model"] == "claude-opus-5-5" and ok.kw["messages"][0]["content"][0]["type"] == "image"
    bad = Assistant(ClaudeProvider(SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(fail=True))))).ask("défaut 1 ?", insp)
    assert "indisponible" in bad["provider"] and bad["observed"]          # grounded local answer instead
    assert Assistant().remote is None                                       # off by default: nothing is sent
