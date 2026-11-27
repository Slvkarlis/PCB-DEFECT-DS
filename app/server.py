"""PCB Intelligence — API + web interface (FastAPI, one process, CPU).

Run from the project root:
    ./.venv/Scripts/python.exe -I app/server.py              # http://127.0.0.1:8000
    ./.venv/Scripts/python.exe -I app/server.py --port 8080 --host 0.0.0.0

API (JSON):
    GET    /api/info                         modules and their availability
    POST   /api/analyze                      multipart: image, board_type, scale, bom (file, optional), identify, sensitivity, gerber (file, optional)
    GET    /api/inspections                  history (summary)
    GET    /api/inspections/{id}             full result
    DELETE /api/inspections/{id}
    GET    /api/inspections/{id}/image       original photo
    GET    /api/inspections/{id}/annotated.jpg
    GET    /api/inspections/{id}/report.pdf
    GET    /api/inspections/{id}/findings.csv
    POST   /api/inspections/{id}/bom         multipart: bom
    POST   /api/inspections/{id}/ask         JSON {"question": "..."}
    GET    /api/stats                        dashboard aggregates
    GET    /api/export.csv                   whole history
    GET    /api/boards  POST /api/boards  DELETE /api/boards/{id}  GET /api/boards/{id}/image
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from pcbdet.service.pipeline import Platform, decode  # noqa: E402
from pcbdet.service.render import annotate  # noqa: E402
from pcbdet.service.report import findings_csv, history_csv, pdf_report  # noqa: E402

MAX_UPLOAD = 80 * 1024 * 1024
STATIC = Path(__file__).with_name("static")


class Question(BaseModel):
    question: str


def create_app(platform: Platform | None = None) -> FastAPI:
    P = platform or Platform()
    app = FastAPI(title="PCB Intelligence", version="0.2.0")

    async def read(f: UploadFile, limit: int = MAX_UPLOAD) -> bytes:
        data = await f.read()
        if not data:
            raise HTTPException(400, "fichier vide")
        if len(data) > limit:
            raise HTTPException(413, "fichier trop grand (80 Mo max)")
        return data

    def get(iid: str) -> dict:
        try:
            r = P.store.get(iid)
        except ValueError:
            r = None
        if r is None:
            raise HTTPException(404, "inspection introuvable")
        return r

    def load_img(iid: str):
        p = P.store.image_path(iid)
        return cv2.imread(str(p), cv2.IMREAD_COLOR) if p else None

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/info")
    def info():
        return P.info()

    @app.post("/api/analyze")
    async def analyze(image: UploadFile = File(...), board_type: str = Form("auto"), scale: str = Form("auto"),
                      identify: bool = Form(True), bom: UploadFile | None = File(None), sensitivity: str = Form("standard"),
                      gerber: UploadFile | None = File(None)):
        if board_type not in ("auto", "bare", "assembled"):
            raise HTTPException(400, "board_type : auto | bare | assembled")
        if sensitivity not in ("standard", "high"):
            raise HTTPException(400, "sensitivity : standard | high")
        if scale not in ("auto", "multi"):
            try:
                float(scale)
            except ValueError:
                raise HTTPException(400, "scale : auto | multi | nombre")
        data = await read(image)
        bom_csv = (await read(bom, 2 * 1024 * 1024)).decode("utf-8-sig", errors="replace") if bom and bom.filename else None
        gtxt = (await read(gerber, 20 * 1024 * 1024)).decode("ascii", errors="replace") if gerber and gerber.filename else None
        try:
            return await run_in_threadpool(P.analyze, data, image.filename or "", board_type, scale, bom_csv, identify, sensitivity, gtxt)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/inspections")
    def inspections(limit: int = 100, offset: int = 0):
        return P.store.list(min(limit, 1000), offset)

    @app.get("/api/inspections/{iid}")
    def inspection(iid: str):
        return get(iid)

    @app.delete("/api/inspections/{iid}")
    def delete(iid: str):
        get(iid)
        return {"deleted": P.store.delete(iid)}

    @app.get("/api/inspections/{iid}/image")
    def image(iid: str):
        get(iid)
        p = P.store.image_path(iid)
        if not p:
            raise HTTPException(404, "image absente")
        return FileResponse(p)

    @app.get("/api/inspections/{iid}/annotated.jpg")
    def annotated(iid: str):
        r = get(iid)
        img = load_img(iid)
        if img is None:
            raise HTTPException(404, "image absente")
        ok, buf = cv2.imencode(".jpg", annotate(img, r), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return Response(buf.tobytes(), media_type="image/jpeg")

    @app.get("/api/inspections/{iid}/report.pdf")
    def report(iid: str):
        r = get(iid)
        pdf = pdf_report(r, load_img(iid))
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="inspection_{iid}.pdf"'})

    @app.get("/api/inspections/{iid}/findings.csv")
    def csv_one(iid: str):
        return Response("﻿" + findings_csv(get(iid)), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="inspection_{iid}.csv"'})

    @app.post("/api/inspections/{iid}/bom")
    async def attach_bom(iid: str, bom: UploadFile = File(...)):
        get(iid)
        text = (await read(bom, 2 * 1024 * 1024)).decode("utf-8-sig", errors="replace")
        return P.attach_bom(iid, text)

    @app.post("/api/inspections/{iid}/ask")
    def ask(iid: str, q: Question):
        get(iid)
        if not q.question.strip():
            raise HTTPException(400, "question vide")
        return P.ask(iid, q.question[:2000])

    @app.get("/api/stats")
    def stats():
        return P.store.stats()

    @app.get("/api/export.csv")
    def export():
        return Response("﻿" + history_csv(P.store.list(100000)), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="historique_inspections.csv"'})

    @app.get("/api/boards")
    def boards():
        return P.library.boards()

    @app.post("/api/boards")
    async def add_board(image: UploadFile = File(...), name: str = Form(...), revision: str = Form(""),
                        notes: str = Form(""), board_type: str = Form(""), bom: UploadFile | None = File(None)):
        if not name.strip():
            raise HTTPException(400, "nom obligatoire")
        try:
            img = decode(await read(image))
        except ValueError as e:
            raise HTTPException(400, str(e))
        bom_csv = (await read(bom, 2 * 1024 * 1024)).decode("utf-8-sig", errors="replace") if bom and bom.filename else None
        return P.library.add(img, name.strip()[:80], revision.strip()[:40], notes.strip()[:500],
                             board_type if board_type in ("bare", "assembled") else "", bom_csv)

    @app.get("/api/boards/{bid}/image")
    def board_image(bid: str):
        if not P.library.get(bid):
            raise HTTPException(404, "carte introuvable")
        return FileResponse(P.library.reference_path(bid))

    @app.delete("/api/boards/{bid}")
    def delete_board(bid: str):
        if not P.library.get(bid):
            raise HTTPException(404, "carte introuvable")
        return {"deleted": P.library.delete(bid)}

    if (STATIC / "assets").exists():
        app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")
    return app


def main():
    import threading
    import webbrowser

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://{a.host}:{a.port}"
    print(f"PCB Intelligence : {url}  (Ctrl+C pour arrêter)")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
