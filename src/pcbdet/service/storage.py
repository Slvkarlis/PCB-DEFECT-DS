"""Inspection history: SQLite (standard library, one file, no server) + images on disk.

    var/platform.db                      table `inspections` (summary columns + full JSON result)
    var/inspections/<id>/original.<ext>  uploaded photo, untouched

SQLite is enough for one station / a demo (thousands of inspections). The summary columns are what
the dashboard aggregates; the JSON keeps everything for the report. Moving to PostgreSQL later only
changes this file.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from pcbdet.common.paths import ROOT

VAR = ROOT / "var"

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    filename TEXT,
    board_type TEXT,
    board_id TEXT,
    verdict TEXT,
    n_defects INTEGER DEFAULT 0,
    n_critical INTEGER DEFAULT 0,
    n_major INTEGER DEFAULT 0,
    n_minor INTEGER DEFAULT 0,
    n_components INTEGER DEFAULT 0,
    bom_status TEXT,
    seconds REAL,
    result TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_insp_created ON inspections(created_at);
"""


class Store:
    def __init__(self, root: Path = VAR):
        self.root = Path(root)
        (self.root / "inspections").mkdir(parents=True, exist_ok=True)
        self.db = self.root / "platform.db"
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def new_id(self) -> str:
        return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

    def dir(self, iid: str) -> Path:
        if not all(ch.isalnum() or ch == "-" for ch in iid):
            raise ValueError("identifiant invalide")
        return self.root / "inspections" / iid

    def save_image(self, iid: str, data: bytes, ext: str) -> Path:
        d = self.dir(iid)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"original{ext}"
        p.write_bytes(data)
        return p

    def image_path(self, iid: str) -> Path | None:
        d = self.dir(iid)
        return next(iter(sorted(d.glob("original.*"))), None) if d.exists() else None

    @staticmethod
    def _summary(r: dict) -> dict:
        d = r.get("modules", {}).get("defects", {})
        cnt = (d.get("verdict") or {}).get("counts", {})
        comp = r.get("modules", {}).get("components", {})
        bom = r.get("modules", {}).get("bom", {})
        ident = (r.get("modules", {}).get("identification", {}) or {}).get("identified") or {}
        return dict(id=r["id"], created_at=r["created_at"], filename=r.get("filename"), board_type=r.get("board_type"),
                    board_id=ident.get("id"), verdict=r.get("verdict", {}).get("verdict"),
                    n_defects=len(d.get("findings", [])), n_critical=cnt.get("critique", 0),
                    n_major=cnt.get("majeur", 0), n_minor=cnt.get("mineur", 0),
                    n_components=len(comp.get("items", [])), bom_status=bom.get("overall"),
                    seconds=r.get("timing_s", {}).get("total"), result=json.dumps(r, ensure_ascii=False))

    def put(self, result: dict) -> None:
        s = self._summary(result)
        cols = ",".join(s)
        with self._lock, self._conn() as c:
            c.execute(f"INSERT OR REPLACE INTO inspections ({cols}) VALUES ({','.join('?' * len(s))})", list(s.values()))

    def get(self, iid: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT result FROM inspections WHERE id=?", (iid,)).fetchone()
        return json.loads(row["result"]) if row else None

    def list(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM inspections ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return [{k: row[k] for k in row.keys() if k != "result"} for row in rows]

    def all_results(self) -> list[dict]:
        with self._conn() as c:
            return [json.loads(r["result"]) for r in c.execute("SELECT result FROM inspections ORDER BY created_at")]

    def delete(self, iid: str) -> bool:
        import shutil
        with self._lock, self._conn() as c:
            n = c.execute("DELETE FROM inspections WHERE id=?", (iid,)).rowcount
        d = self.dir(iid)
        if d.exists():
            shutil.rmtree(d)
        return n > 0

    def stats(self) -> dict:
        with self._conn() as c:
            tot = c.execute("SELECT COUNT(*) n, AVG(seconds) s, SUM(n_defects) d, SUM(n_components) k FROM inspections").fetchone()
            by_verdict = {r["verdict"] or "—": r["n"] for r in c.execute(
                "SELECT verdict, COUNT(*) n FROM inspections GROUP BY verdict")}
            by_day = [dict(r) for r in c.execute(
                "SELECT substr(created_at,1,10) day, COUNT(*) n, SUM(verdict='NON CONFORME') rejected "
                "FROM inspections GROUP BY day ORDER BY day DESC LIMIT 30")]
            by_board = [dict(r) for r in c.execute(
                "SELECT COALESCE(board_id,'(non identifiée)') board, COUNT(*) n, SUM(verdict='NON CONFORME') rejected "
                "FROM inspections GROUP BY board ORDER BY n DESC LIMIT 20")]
        defect_types: dict[str, int] = {}
        comp_types: dict[str, int] = {}
        conf_sum, conf_n = 0.0, 0
        for r in self.all_results():
            for f in r.get("modules", {}).get("defects", {}).get("findings", []):
                defect_types[f["label"]] = defect_types.get(f["label"], 0) + 1
                conf_sum += f["score"]
                conf_n += 1
            for it in r.get("modules", {}).get("components", {}).get("items", []):
                comp_types[it["label"]] = comp_types.get(it["label"], 0) + 1
        n = tot["n"] or 0
        rejected = by_verdict.get("NON CONFORME", 0)
        return {
            "inspections": n, "mean_seconds": round(tot["s"] or 0, 2), "defects": tot["d"] or 0,
            "components": tot["k"] or 0, "by_verdict": by_verdict,
            "reject_rate": round(rejected / n, 4) if n else None,
            "defects_per_board": round((tot["d"] or 0) / n, 3) if n else None,
            "mean_defect_confidence": round(conf_sum / conf_n, 3) if conf_n else None,
            "defect_types": dict(sorted(defect_types.items(), key=lambda kv: -kv[1])),
            "component_types": dict(sorted(comp_types.items(), key=lambda kv: -kv[1])),
            "by_day": by_day[::-1], "by_board": by_board,
        }
