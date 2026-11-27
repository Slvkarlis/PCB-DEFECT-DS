"""Severity of a bare-PCB defect and the board verdict.

This is an EXPERT RULE, not a learned or measured quantity. It encodes what each defect type does to
the circuit (IPC-A-600 style reasoning), so that the report can sort findings and give a verdict:

  critique : breaks or bridges a conductor -> the board does not work as designed
  majeur   : reduces a conductor or a hole -> reliability / assembly risk, often rejected
  mineur   : cosmetic or possibly removable (scratch, dust) -> to be checked by a person

Confidence is kept separate: a low-confidence critical finding is still shown as critical but
flagged "à confirmer". The verdict therefore never hides a possible critical defect.
"""
from __future__ import annotations

LEVELS = ("critique", "majeur", "mineur")

DEFECT_SEVERITY = {
    "open": "critique",                     # conductor interrupted
    "short": "critique",                    # two conductors bridged
    "missing_hole": "critique",             # no via / pin hole: part cannot be mounted or layers not linked
    "mouse_bite": "majeur",                 # conductor narrowed (current capacity, future open)
    "spur": "majeur",                       # copper protrusion (future short, reduced spacing)
    "spurious_copper": "majeur",            # extra copper (spacing violation, possible short)
    "pin_hole": "majeur",                   # void in copper
    "hole_breakout": "majeur",              # hole not centred on its pad (annular ring broken)
    "scratch": "mineur",
    "foreign_object_conductor": "mineur",   # may be dust: remove and re-inspect
    "foreign_object_base": "mineur",
}

LABELS_FR = {
    "open": "piste coupée", "short": "court-circuit", "mouse_bite": "morsure", "spur": "éperon",
    "spurious_copper": "cuivre en trop", "pin_hole": "trou d'épingle", "missing_hole": "trou manquant",
    "hole_breakout": "trou décentré", "scratch": "rayure", "foreign_object_conductor": "corps étranger (cuivre)",
    "foreign_object_base": "corps étranger (substrat)",
}

# a finding scoring below this is reported but marked "à confirmer"
CONFIRM_BELOW = 0.5


def severity_of(cls: str) -> str:
    return DEFECT_SEVERITY.get(cls, "majeur")


def verdict(findings: list[dict]) -> dict:
    """CONFORME / À VÉRIFIER / NON CONFORME from the findings (each has 'severity' and 'score')."""
    n = {lv: sum(1 for f in findings if f["severity"] == lv) for lv in LEVELS}
    if n["critique"] or n["majeur"]:
        v, why = "NON CONFORME", f"{n['critique']} défaut(s) critique(s), {n['majeur']} majeur(s)"
    elif n["mineur"]:
        v, why = "À VÉRIFIER", f"{n['mineur']} défaut(s) mineur(s) à contrôler"
    else:
        v, why = "CONFORME", "aucun défaut détecté"
    return {"verdict": v, "reason": why, "counts": n,
            "caveat": "Le détecteur trouve environ 85 % des défauts sur des stations connues ; "
                      "« conforme » signifie « aucun défaut trouvé », pas « carte garantie »."}
