"""Exports of one inspection: PDF inspection report (reportlab) and CSV tables."""
from __future__ import annotations

import csv
import io

import cv2
import numpy as np

from pcbdet.service.render import annotate

VERDICT_COLOR = {"CONFORME": "#1F6B4F", "À VÉRIFIER": "#9A6B00", "NON CONFORME": "#B3261E"}


def findings_csv(result: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out, delimiter=";")
    w.writerow(["inspection", "module", "id", "type", "classe", "gravité", "confiance", "x1", "y1", "x2", "y2", "à confirmer"])
    m = result.get("modules", {})
    for f in m.get("defects", {}).get("findings", []):
        w.writerow([result["id"], "défaut", f["id"], f["label"], f["class"], f["severity"], f"{f['score']:.4f}", *f["box"],
                    "oui" if f["to_confirm"] else "non"])
    for it in m.get("components", {}).get("items", []):
        w.writerow([result["id"], "composant", it["id"], it["label"], it["class"], "", f"{it['score']:.4f}", *it["box"], ""])
    return out.getvalue()


def history_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    if not rows:
        return ""
    w = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter=";")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def pdf_report(result: dict, img: np.ndarray | None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=17, spaceAfter=4, textColor=colors.HexColor("#0F2A22"))
    H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#0F2A22"))
    P = ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.5, leading=12.5)
    S = ParagraphStyle("s", parent=P, fontSize=8, leading=10, textColor=colors.HexColor("#555555"))

    def table(data, widths, head_bg="#E8EEE6"):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(head_bg)), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BBBBBB")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
        return t

    m = result.get("modules", {})
    v = result.get("verdict", {})
    story = [Paragraph("Rapport d'inspection de circuit imprimé", H1),
             Paragraph(f"Inspection <b>{result['id']}</b> · {result['created_at'].replace('T', ' ')} · fichier « {result.get('filename') or '—'} » · "
                       f"{result['image_size'][0]}×{result['image_size'][1]} px · type de carte : "
                       f"{ {'bare': 'nue', 'assembled': 'assemblée'}.get(result.get('board_type'), result.get('board_type') or '—') }", S),
             Spacer(1, 6)]
    vc = VERDICT_COLOR.get(v.get("verdict"), "#333333")
    story += [Paragraph(f"<font color='{vc}' size='15'><b>{v.get('verdict', '—')}</b></font> &nbsp; {v.get('reason', '')}", P),
              Paragraph(v.get("caveat", ""), S), Spacer(1, 6)]

    if img is not None:
        vis = annotate(img, result, max_side=1600)
        jpg = io.BytesIO(cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        wmax, hmax = 180 * mm, 120 * mm
        r = min(wmax / vis.shape[1], hmax / vis.shape[0])
        story += [Image(jpg, width=vis.shape[1] * r, height=vis.shape[0] * r),
                  Paragraph("Cadres : rouge = critique, orange = majeur, jaune = mineur (numéro = n° du défaut) ; bleu = composant ; "
                            "zones colorées « A » = anomalies de carte assemblée.", S)]

    ident = m.get("identification") or {}
    if ident.get("status") == "ok":
        b = ident.get("identified")
        story += [Paragraph("Identification de la carte", H2),
                  Paragraph(f"<b>{b['name']} {b.get('revision', '')}</b> — confiance {ident['confidence']} ({b['inliers']} correspondances cohérentes)"
                            if b else "Carte non reconnue dans la bibliothèque.", P)]

    d = m.get("defects", {})
    if d.get("status") == "ok":
        story.append(Paragraph(f"Défauts du circuit nu ({len(d['findings'])})", H2))
        story.append(Paragraph(f"Modèle {d.get('model')} · échelle {d.get('scale_mode')} · {d.get('tiles')} tuiles · {d['timing_s']['total']:.1f} s", S))
        if d["findings"]:
            rows = [["N°", "Type", "Gravité", "Confiance", "Position (x, y)", "Taille (px)", "À confirmer"]]
            for f in d["findings"]:
                rows.append([f["id"], f["label"], f["severity"], f"{f['score']:.2f}", f"{f['center'][0]:.0f}, {f['center'][1]:.0f}",
                             f"{f['size_px'][0]:.0f}×{f['size_px'][1]:.0f}", "oui" if f["to_confirm"] else ""])
            story.append(table(rows, [10 * mm, 42 * mm, 20 * mm, 20 * mm, 32 * mm, 24 * mm, 22 * mm]))
    elif d:
        story += [Paragraph("Défauts du circuit nu", H2), Paragraph(f"Module non exécuté : {d.get('reason', d.get('status'))}", S)]

    c = m.get("components", {})
    if c.get("status") == "ok":
        story.append(Paragraph(f"Composants détectés ({len(c['items'])})", H2))
        rows = [["Type", "Nombre", "Rôle habituel"]] + [[c["catalog"].get(k, {}).get("label", k), n, Paragraph(c["catalog"].get(k, {}).get("role", ""), S)]
                                                        for k, n in sorted(c["counts"].items(), key=lambda kv: -kv[1])]
        story.append(table(rows, [45 * mm, 18 * mm, 117 * mm]))

    mk = m.get("markings", {})
    if mk.get("status") == "ok":
        story.append(Paragraph(f"Marquages des circuits intégrés — EXPÉRIMENTAL ({mk['n_read']} lu(s) sur {len(mk['items'])})", H2))
        rows = [["Composant", "Texte lu", "Confiance"]] + [
            [f"n°{it['component_id']}", it.get("text") or it.get("reason", "illisible"),
             f"{min(l['conf'] for l in it['lines']):.2f}" if it["lines"] else ""] for it in mk["items"]]
        story.append(table(rows, [25 * mm, 120 * mm, 25 * mm]))
        story.append(Paragraph(mk.get("caveat", ""), S))

    g = m.get("design_compare", {})
    if g.get("status") in ("ok", "alignement douteux"):
        story.append(Paragraph(f"Comparaison au Gerber cuivre — EXPÉRIMENTAL ({g['n_findings']} écart(s))", H2))
        al = g["alignment"]
        story.append(Paragraph(f"Alignement : corrélation ECC {al['ecc']:.3f} ({g['status']}), rotation {al['rotation']}°, "
                               f"canal {al['copper_channel']}, accord pixel {al['pixel_agreement']:.1%} · tolérance {g['tolerance_mm']} mm", S))
        if g["findings"]:
            rows = [["N°", "Écart", "Surface (mm²)", "Position sur le plan (mm)"]] + [
                [f"G{f['id']}", f["label"], f"{f['area_mm2']:.3f}", f"{f['design_xy_mm'][0]:.2f}, {f['design_xy_mm'][1]:.2f}"] for f in g["findings"]]
            story.append(table(rows, [14 * mm, 80 * mm, 28 * mm, 58 * mm]))
        story.append(Paragraph("Méthode validée uniquement sur des cartes synthétiques : à confirmer visuellement.", S))
    elif g:
        story += [Paragraph("Comparaison au Gerber", H2), Paragraph(g.get("reason", g.get("error", g.get("status", ""))), S)]

    a = m.get("pcba_anomaly", {})
    if a.get("status") == "ok":
        story.append(Paragraph("Anomalies de la carte assemblée (PatchCore, non supervisé)", H2))
        story.append(Paragraph(f"Produit reconnu : <b>{a['product']}</b> · score {a['score']:.2f} / seuil {a['threshold']:.2f} → "
                               f"<b>{'anomalie' if a['anomalous'] else 'normale'}</b>. {a.get('threshold_rule', '')}.", P))
        if a.get("regions"):
            rows = [["Zone", "Intensité (× seuil)", "Surface (% image)", "Boîte (px)"]] + [
                [f"A{z['id']}", f"{z['peak'] / a['threshold']:.2f}", f"{z['area_pct']:.1f}", ", ".join(f"{v:.0f}" for v in z["box"])] for z in a["regions"]]
            story.append(table(rows, [18 * mm, 35 * mm, 35 * mm, 92 * mm]))
        story.append(Paragraph("La carte de chaleur indique où la photo diffère des cartes normales du même produit ; "
                               "la nature du défaut doit être confirmée visuellement.", S))
    elif a:
        story += [Paragraph("Anomalies de la carte assemblée", H2), Paragraph(a.get("reason", a.get("status", "")), S)]

    bom = m.get("bom", {})
    if bom.get("rows"):
        story.append(Paragraph(f"Vérification de la BOM : {bom['overall']}", H2))
        rows = [["Type", "Attendu", "Détecté", "Écart", "Statut", "Remarque"]] + [
            [r["label"], r["expected"], r["detected"], f"{r['delta']:+d}", r["status"], Paragraph(r["note"], S)] for r in bom["rows"]]
        story.append(table(rows, [38 * mm, 16 * mm, 16 * mm, 14 * mm, 24 * mm, 72 * mm]))
        story.append(Paragraph("Non vérifiable sur image : " + ", ".join(bom.get("not_checkable", [])) + ". " + bom.get("caveat", ""), S))

    story += [Paragraph("Limites", H2),
              Paragraph("Ce rapport est produit automatiquement par des modèles de vision. Il signale des anomalies visuelles ; "
                        "il ne remplace ni un test électrique ni l'avis d'un opérateur. Sur une caméra ou une usine jamais vues, "
                        "le détecteur doit être adapté avec quelques images annotées avant d'être utilisé.", S)]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"Inspection {result['id']}", author="PCB Intelligence")
    doc.build(story)
    return buf.getvalue()
