"""Render docs/guide/GUIDE_TP.md (a small Markdown dialect) to docs/guide/GUIDE_TP_PCB_Intelligence.pdf.

Dialect: %title / %subtitle / %meta header lines; "# " = part (new page, in the table of contents), "## " = step,
"### " = sub-heading; ``` code blocks; :::objectif|explication|verif|resultat|attention|question boxes; tables with
"|"; "- " bullets and "1. " numbered lists; ![caption](path) images; **bold**, *italic*, `code` inline.
Fonts: Calibri / Consolas from Windows (accents, ≈, →, ≥ render correctly); falls back to Helvetica/Courier.

Course boxes: :::image (simple analogy), :::retenir (key points), :::mots (vocabulary). A line starting with ">> "
draws a flow diagram: ">> Photo | Identification | Verdict" -> boxes joined by arrows.

Run: ./.venv/Scripts/python.exe -I scripts/make_guide_pdf.py                     (TP guide, default)
     ./.venv/Scripts/python.exe -I scripts/make_guide_pdf.py --src docs/cours_complet --out docs/cours_complet/COURS_PCB_Intelligence.pdf --footer "Cours — PCB Intelligence" --note "..."
     (--src may be a folder: its *.md files are concatenated in name order)
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from pcbdet.common.paths import ROOT

SRC = ROOT / "docs/guide/GUIDE_TP.md"
OUT = ROOT / "docs/guide/GUIDE_TP_PCB_Intelligence.pdf"
INK, ACCENT, MUTED = colors.HexColor("#14261F"), colors.HexColor("#1F6F50"), colors.HexColor("#5B6762")
BOX = {  # kind: (title, border, background)
    "objectif": ("Objectif", "#1F6F50", "#EAF4EF"),
    "explication": ("Explication", "#3A5A8C", "#EEF2F9"),
    "verif": ("Vérification", "#2E7D32", "#EDF7EE"),
    "resultat": ("Résultat attendu / mesuré", "#6A4C93", "#F3EFF8"),
    "attention": ("Attention", "#B5541B", "#FCF1EA"),
    "question": ("Questions", "#7A6A1A", "#FAF6E4"),
    "image": ("Image simple", "#C27C0E", "#FDF5E6"),
    "retenir": ("À retenir", "#1F6F50", "#E3F1EA"),
    "mots": ("Mots à connaître", "#555F66", "#F1F3F4"),
}
GUIDE_NOTE = ("Ce guide reprend, étape par étape, tout le travail réalisé sur le projet : chaque commande, chaque "
              "choix et chaque résultat mesuré. Les chiffres viennent des fichiers de <font face='%s'>reports/</font>.")


def fonts() -> tuple[str, str, str, str]:
    win = Path("C:/Windows/Fonts")
    try:
        pdfmetrics.registerFont(TTFont("Body", str(win / "calibri.ttf")))
        pdfmetrics.registerFont(TTFont("Body-B", str(win / "calibrib.ttf")))
        pdfmetrics.registerFont(TTFont("Body-I", str(win / "calibrii.ttf")))
        pdfmetrics.registerFont(TTFont("Body-BI", str(win / "calibriz.ttf")))
        pdfmetrics.registerFont(TTFont("Mono", str(win / "consola.ttf")))
        from reportlab.pdfbase.pdfmetrics import registerFontFamily
        registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
        return "Body", "Body-B", "Body-I", "Mono"
    except Exception:  # noqa: BLE001
        return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Courier"


F, FB, FI, FM = fonts()
ST = {
    "title": ParagraphStyle("title", fontName=FB, fontSize=30, leading=36, textColor=INK, alignment=TA_CENTER, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName=F, fontSize=15, leading=20, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=18),
    "meta": ParagraphStyle("meta", fontName=FI, fontSize=10.5, leading=14, textColor=MUTED, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName=FB, fontSize=21, leading=26, textColor=ACCENT, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName=FB, fontSize=14, leading=18, textColor=INK, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", fontName=FB, fontSize=11.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", fontName=F, fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=5),
    "li": ParagraphStyle("li", fontName=F, fontSize=10.5, leading=14, textColor=INK, leftIndent=14, bulletIndent=3, spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName=F, fontSize=9, leading=11.5, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName=FB, fontSize=9, leading=11.5, textColor=colors.white),
    "code": ParagraphStyle("code", fontName=FM, fontSize=8.6, leading=11, textColor=colors.HexColor("#1B1B1B")),
    "boxt": ParagraphStyle("boxt", fontName=FB, fontSize=10, leading=13, spaceAfter=3),
    "cap": ParagraphStyle("cap", fontName=FI, fontSize=9, leading=12, textColor=MUTED, alignment=TA_CENTER, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName=FB, fontSize=11.5, leading=17, textColor=INK),
    "toc2": ParagraphStyle("toc2", fontName=F, fontSize=10, leading=13.5, leftIndent=14, textColor=MUTED),
}


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", lambda m: f'<font face="{FM}" size="9" color="#7A2E12">{m.group(1)}</font>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?!\w)", r"<i>\1</i>", t)
    t = re.sub(r"(https?://[^\s<)]+)", r'<link href="\1" color="#1F6F50">\1</link>', t)
    return t


class Doc(BaseDocTemplate):
    def __init__(self, path, footer="TP — PCB Intelligence", **kw):
        self.footer = footer
        super().__init__(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm, **kw)
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [fr], onPage=lambda c, d: None),
                               PageTemplate("body", [fr], onPage=self.decor)])
        self.part = ""

    def decor(self, c, d):
        c.saveState()
        c.setFont(F, 8.5)
        c.setFillColor(MUTED)
        c.drawString(20 * mm, 10 * mm, self.footer)
        c.drawRightString(A4[0] - 20 * mm, 10 * mm, f"{self.part}   ·   page {d.page}")
        c.setStrokeColor(colors.HexColor("#CFDAD4"))
        c.line(20 * mm, 13.5 * mm, A4[0] - 20 * mm, 13.5 * mm)
        c.restoreState()

    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ("h1", "h2"):
            txt = fl.getPlainText()
            if fl.style.name == "h1":
                self.part = txt
            key = f"k{id(fl)}"
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (0 if fl.style.name == "h1" else 1, txt, self.page, key))


def table(rows: list[list[str]], width: float):
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    data = [[Paragraph(inline(c), ST["cellh"] if i == 0 else ST["cell"]) for c in r] for i, r in enumerate(rows)]
    # column widths proportional to the longest text, bounded
    lens = [max(min(len(r[j]), 60) for r in rows) + 4 for j in range(n)]
    tot = sum(lens)
    t = Table(data, colWidths=[width * x / tot for x in lens], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D3CE")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8F6")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return t


def code_block(lines: list[str], width: float):
    pre = Preformatted("\n".join(lines), ST["code"], maxLineLength=96, newLineChars="  ")
    t = Table([[pre]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F2F2EE")),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor("#9AA59F")),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    return [t, Spacer(1, 6)]


def flow(steps: list[str], width: float):
    """A row of boxes joined by arrows (simple flow diagram)."""
    n = len(steps)
    arrow_w = 7 * mm
    box_w = (width - arrow_w * (n - 1)) / n
    st = ParagraphStyle("flow", parent=ST["cell"], alignment=TA_CENTER, fontSize=8.8, leading=11)
    cells, widths, styles = [], [], []
    for k, s in enumerate(steps):
        if k:
            cells.append(Paragraph('<font color="#1F6F50" size="14">→</font>', ParagraphStyle("arr", parent=st, leading=16)))
            widths.append(arrow_w)
        cells.append(Paragraph(inline(s), st))
        widths.append(box_w)
        col = len(cells) - 1
        styles += [("BACKGROUND", (col, 0), (col, 0), colors.HexColor("#EAF4EF")),
                   ("BOX", (col, 0), (col, 0), 0.8, colors.HexColor("#1F6F50"))]
    t = Table([cells], colWidths=widths)
    t.setStyle(TableStyle(styles + [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return [t, Spacer(1, 8)]


def box(kind: str, body: list, width: float):
    title, border, bg = BOX[kind]
    head = Paragraph(title, ParagraphStyle("bt", parent=ST["boxt"], textColor=colors.HexColor(border)))
    t = Table([[[head] + body]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(border)),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9)]))
    return [t, Spacer(1, 7)]


def blocks(lines: list[str], width: float) -> list:
    """Paragraphs, lists, tables, code and images (used at top level and inside boxes)."""
    out, i, para = [], 0, []

    def flush():
        if para:
            out.append(Paragraph(inline(" ".join(para)), ST["p"]))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush()
            i += 1
            continue
        if s.startswith("```"):
            flush()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out += code_block(lines[i + 1:j], width)
            i = j + 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            out += [table(rows, width), Spacer(1, 7)]
            continue
        if s.startswith(">> "):
            flush()
            out += flow([c.strip() for c in s[3:].split("|")], width)
            i += 1
            continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
        if m:
            flush()
            p = ROOT / m.group(2)
            if p.exists():
                from reportlab.lib.utils import ImageReader
                iw, ih = ImageReader(str(p)).getSize()
                w = min(width, iw)
                h = w * ih / iw
                if h > 120 * mm:
                    h, w = 120 * mm, 120 * mm * iw / ih
                out += [KeepTogether([Image(str(p), width=w, height=h), Paragraph(inline(m.group(1)), ST["cap"])])]
            else:
                out.append(Paragraph(f"[image manquante : {html.escape(m.group(2))}]", ST["cap"]))
            i += 1
            continue
        m = re.match(r"(- |\d+\. )(.*)", s)
        if m:
            flush()
            bullet = "•" if m.group(1) == "- " else m.group(1).strip()
            text = m.group(2)
            j = i + 1
            while j < len(lines) and lines[j].startswith("   ") and lines[j].strip() and not re.match(r"(- |\d+\. )", lines[j].strip()):
                text += " " + lines[j].strip()
                j += 1
            out.append(Paragraph(inline(text), ST["li"], bulletText=bullet))
            i = j
            continue
        para.append(s)
        i += 1
    flush()
    return out


def build(src: Path = SRC, out: Path = OUT, footer: str = "TP — PCB Intelligence", note: str = GUIDE_NOTE % FM) -> None:
    files = sorted(src.glob("*.md")) if src.is_dir() else [src]
    text = "\n".join(f.read_text(encoding="utf-8") for f in files).splitlines()
    meta = {k: "" for k in ("title", "subtitle", "meta")}
    W = A4[0] - 40 * mm
    story = []
    body: list[str] = []
    i = 0
    toc = TableOfContents(levelStyles=[ST["toc1"], ST["toc2"]], dotsMinLevel=0)

    def flush_body():
        story.extend(blocks(body, W))
        body.clear()

    first_part = True
    while i < len(text):
        ln = text[i]
        if ln.startswith("%"):
            k, _, v = ln[1:].partition(" ")
            meta[k] = v
            i += 1
            if not ln.startswith("%meta"):
                continue
            story += [Spacer(1, 55 * mm), Paragraph(inline(meta["title"]), ST["title"]), Paragraph(inline(meta["subtitle"]), ST["subtitle"]),
                      Spacer(1, 8 * mm), Paragraph(inline(meta["meta"]), ST["meta"]), Spacer(1, 70 * mm),
                      Paragraph(note, ST["meta"]),
                      NextPageTemplate("body"), PageBreak(), Paragraph("Sommaire", ST["h1"]), toc]
            continue
        if ln.startswith("# "):
            flush_body()
            story.append(PageBreak())
            story.append(Paragraph(inline(ln[2:]), ST["h1"]))
            first_part = False
        elif ln.startswith("## "):
            flush_body()
            story.append(Paragraph(inline(ln[3:]), ST["h2"]))
        elif ln.startswith("### "):
            flush_body()
            story.append(Paragraph(inline(ln[4:]), ST["h3"]))
        elif ln.startswith(":::") and ln[3:].strip() in BOX:
            flush_body()
            kind = ln[3:].strip()
            j = i + 1
            while j < len(text) and text[j].strip() != ":::":
                j += 1
            story += box(kind, blocks(text[i + 1:j], W - 20), W)
            i = j + 1
            continue
        else:
            body.append(ln)
        i += 1
    flush_body()
    doc = Doc(out, footer=footer, title=meta["title"], author="PCB Intelligence", subject=meta["subtitle"])
    doc.multiBuild(story)
    print("->", out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC), help="Markdown file, or folder of *.md files concatenated in name order")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--footer", default="TP — PCB Intelligence")
    ap.add_argument("--note", default=None, help="text under the cover title (default: the TP guide note)")
    a = ap.parse_args()
    build(Path(a.src) if Path(a.src).is_absolute() else ROOT / a.src, Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out,
          a.footer, a.note if a.note is not None else GUIDE_NOTE % FM)
