"""BOM (bill of materials) verification: expected component counts vs detected counts.

Input: a CSV (comma or semicolon) with at least a designator column OR a type column, and optionally a
quantity column. Typical exports (KiCad, Altium, JLCPCB) work:
    Designator;Quantity;Comment          ->  "R1,R2,R7";3;"10k"
    Reference,Value,Type                 ->  C3,100nF,capacitor

Each line is mapped to a canonical component class (pcbdet.service.components.CATALOG) from its type
text (FR/EN keywords) or, failing that, from the designator prefix (R12 -> resistor).

What CAN be checked from an image: the NUMBER of parts of each type. What CANNOT: values (10 k vs
1 k), exact references (STM32F103 vs F401) and orientation - those need OCR or an electrical test,
so they are reported as "non vérifiable" instead of being guessed.
"""
from __future__ import annotations

import csv
import io
import re

from pcbdet.service.components import CATALOG, label_fr

KEYWORDS = [  # (regex on the lower-cased type / comment / footprint text, class) - first match wins
    (r"electrolyt|électrolyt|elko|cap.*pol|cp_elec", "electrolytic_capacitor"),
    (r"r[ée]seau de r|resistor ?network|r[- ]?array|rn\d", "resistor_network"),
    (r"ferrite|bead", "ferrite_bead"),
    (r"\bled\b|light emitting", "led"),
    (r"diode|zener|schottky|tvs|rectifier|redresseur", "diode"),
    (r"transistor|mosfet|bjt|\bfet\b|npn|pnp", "transistor"),
    (r"crystal|quartz|oscillat|xtal|\bclock\b|horloge", "clock"),
    (r"inductor|inductance|\bself\b|choke", "inductor"),
    (r"capacitor|condensateur|\bcap\b", "capacitor"),
    (r"resistor|r[ée]sistance|\bres\b", "resistor"),
    (r"connector|connecteur|header|socket|\bjack\b|terminal|usb|embase", "connector"),
    (r"button|bouton|push|tact", "button"),
    (r"switch|interrupteur", "switch"),
    (r"jumper|cavalier|strap", "jumper"),
    (r"test ?point", "test_point"),
    (r"\bic\b|circuit int|microcontr|mcu|regulat|r[ée]gulateur|op-?amp|ampli|memory|m[ée]moire|eeprom|driver|\bsoic|\bqfp|\bdip\b|\bsot-?23-?[56]", "ic"),
]

PREFIX = [("RN", "resistor_network"), ("FB", "ferrite_bead"), ("LED", "led"), ("TP", "test_point"), ("JP", "jumper"),
          ("SW", "switch"), ("CN", "connector"), ("XTAL", "clock"), ("IC", "ic"), ("R", "resistor"),
          ("C", "capacitor"), ("L", "inductor"), ("D", "diode"), ("Q", "transistor"), ("T", "transistor"),
          ("U", "ic"), ("J", "connector"), ("P", "connector"), ("Y", "clock"), ("X", "clock"), ("S", "switch")]

COLS = {
    "designator": ["designator", "designators", "reference", "references", "ref", "refdes", "repère", "repere", "référence", "reference designator"],
    "quantity": ["quantity", "qty", "qté", "qte", "quantité", "quantite", "nombre", "count"],
    "type": ["type", "category", "catégorie", "categorie", "class", "classe", "component", "composant", "part type"],
    "comment": ["comment", "value", "valeur", "description", "désignation", "designation", "part", "footprint", "package", "boîtier"],
}


def _find(header: list[str], key: str) -> int | None:
    h = [x.strip().lower() for x in header]
    for name in COLS[key]:
        if name in h:
            return h.index(name)
    return None


def split_designators(s: str) -> list[str]:
    """'R1, R2 R5-R7' -> ['R1','R2','R5','R6','R7']."""
    out = []
    for tok in re.split(r"[,;\s]+", s.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"([A-Za-z]+)(\d+)-(?:[A-Za-z]+)?(\d+)", tok)
        if m and int(m.group(3)) >= int(m.group(2)) and int(m.group(3)) - int(m.group(2)) < 500:
            out += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(3)) + 1)]
        else:
            out.append(tok)
    return out


def classify(text: str, designator: str = "") -> str | None:
    t = text.lower()
    for rx, cls in KEYWORDS:
        if re.search(rx, t):
            return cls
    d = designator.strip().upper()
    for p, cls in PREFIX:
        if re.fullmatch(p + r"\d+[A-Z]?", d):
            return cls
    return None


def parse_bom(data: bytes | str) -> dict:
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
    sample = text[:4096]
    delim = ";" if sample.count(";") > sample.count(",") else ("\t" if sample.count("\t") > sample.count(",") else ",")
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("BOM vide : il faut une ligne d'en-tête et au moins une ligne")
    header, body = rows[0], rows[1:]
    i_des, i_qty, i_type, i_com = (_find(header, k) for k in ("designator", "quantity", "type", "comment"))
    if i_des is None and i_type is None:
        raise ValueError("colonnes introuvables : il faut une colonne « Designator/Référence » ou « Type » "
                         f"(en-tête lu : {header})")
    lines, unknown = [], []
    for k, r in enumerate(body, start=2):
        get = lambda i: r[i].strip() if i is not None and i < len(r) else ""  # noqa: E731
        des = split_designators(get(i_des)) if i_des is not None else []
        qty_txt = get(i_qty)
        try:
            qty = int(float(qty_txt.replace(",", "."))) if qty_txt else max(1, len(des))
        except ValueError:
            qty = max(1, len(des))
        text = " ".join(x for x in (get(i_type), get(i_com)) if x)
        cls = classify(text, des[0] if des else "")
        line = {"line": k, "designators": des, "quantity": qty, "text": text, "class": cls}
        (lines if cls else unknown).append(line)
    expected: dict[str, int] = {}
    for ln in lines:
        expected[ln["class"]] = expected.get(ln["class"], 0) + ln["quantity"]
    return {"lines": lines, "unrecognised": unknown, "expected": expected, "delimiter": delim}


def verify(bom: dict, detected: dict[str, int], supported: set[str]) -> dict:
    """Compare expected vs detected counts. `supported` = classes the detector can actually see."""
    rows = []
    for cls in sorted(set(bom["expected"]) | set(detected), key=lambda c: label_fr(c)):
        exp, det = bom["expected"].get(cls, 0), detected.get(cls, 0)
        if cls not in supported:
            status = "non vérifiable"
            note = "le détecteur ne connaît pas ce type"
        elif exp == det:
            status, note = "OK", ""
        elif det < exp:
            status, note = "manquant", f"{exp - det} non trouvé(s) : absent(s) OU non détecté(s)"
        else:
            status, note = "en trop", f"{det - exp} de plus que prévu : ajout, erreur de BOM ou fausse détection"
        rows.append({"class": cls, "label": label_fr(cls), "expected": exp, "detected": det,
                     "delta": det - exp, "status": status, "note": note})
    checked = [r for r in rows if r["status"] != "non vérifiable"]
    if not checked:
        overall = "NON VÉRIFIABLE"
    elif all(r["status"] == "OK" for r in checked):
        overall = "CONFORME"
    else:
        overall = "ÉCARTS"
    return {"overall": overall, "rows": rows,
            "not_checkable": ["valeurs (ex. 10 kΩ / 1 kΩ)", "références exactes des circuits intégrés",
                              "orientation / polarité"],
            "unrecognised_lines": bom.get("unrecognised", []),
            "caveat": "Un écart signale une différence entre le comptage automatique et la BOM, pas une "
                      "preuve : un composant caché, mal éclairé ou non appris peut être manqué."}


def known_classes() -> list[str]:
    return list(CATALOG)
