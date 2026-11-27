"""PCB assistant: answers questions about ONE inspection, grounded in what the models found.

Architecture (docs/PLATEFORME.md, D-P07):
    inspection result (detectors, BOM, identification)  ->  build_context()  ->  provider.answer()
The detectors are the source of truth for "what is on the board"; the language part only explains.
Every answer is split into three parts so that the user can tell them apart:
    observé      : what the models measured (with confidence)
    interprétation : what it usually means (general electronics knowledge)
    à vérifier   : what only an electrical / visual check by a person can confirm

Providers:
  - LocalProvider (default, always available): deterministic, rule-based answers built from the
    context. No language model; it cannot "see" the image beyond the detector outputs.
  - a vision-language provider (Claude API or a local VLM) plugs in through the same `answer()`
    interface; the choice is open (user decision pending). It will receive the same context plus
    the image, and must keep the same three-part structure.
"""
from __future__ import annotations

import re

from pcbdet.service.components import CATALOG
from pcbdet.service.severity import LABELS_FR

EFFECT = {  # what a bare-PCB defect does electrically (general knowledge)
    "open": "le conducteur est interrompu : le signal ou l'alimentation n'arrive plus au composant",
    "short": "deux conducteurs sont reliés : court-circuit possible entre deux signaux ou avec l'alimentation",
    "missing_hole": "un trou métallisé manque : le composant ne peut pas être monté ou les couches ne sont pas reliées",
    "mouse_bite": "la piste est rongée : section réduite, risque d'échauffement ou de coupure ultérieure",
    "spur": "une excroissance de cuivre réduit l'isolement avec la piste voisine : risque de court-circuit",
    "spurious_copper": "du cuivre résiduel peut créer un pont ou réduire l'isolement",
    "pin_hole": "un vide dans le cuivre réduit la section ou la tenue de la métallisation",
    "hole_breakout": "le trou sort de sa pastille : collerette rompue, mauvaise brasure possible",
    "scratch": "rayure superficielle : souvent cosmétique, à vérifier si elle touche le cuivre",
    "foreign_object_conductor": "un corps étranger sur le cuivre (poussière, résidu) : nettoyer puis réinspecter",
    "foreign_object_base": "un corps étranger sur le substrat : nettoyer puis réinspecter",
}

CHECK = {
    "open": "test de continuité à l'ohmmètre entre les deux extrémités de la piste",
    "short": "test d'isolement entre les deux réseaux concernés (pas de continuité attendue)",
    "missing_hole": "contrôle visuel au microscope / contre le plan de perçage",
    "mouse_bite": "mesure de la largeur de piste restante contre la règle de conception",
    "spur": "mesure de l'espacement restant et test d'isolement",
    "spurious_copper": "test d'isolement avec les pistes voisines",
    "pin_hole": "contrôle au microscope",
    "hole_breakout": "contrôle de la collerette au microscope",
    "scratch": "contrôle visuel : le cuivre est-il atteint ?",
    "foreign_object_conductor": "nettoyage puis nouvelle inspection",
    "foreign_object_base": "nettoyage puis nouvelle inspection",
}


def region(center: list[float], size: list[int]) -> str:
    x, y = center[0] / max(size[0], 1), center[1] / max(size[1], 1)
    v = "haut" if y < 1 / 3 else ("bas" if y > 2 / 3 else "milieu")
    h = "gauche" if x < 1 / 3 else ("droite" if x > 2 / 3 else "centre")
    return "centre" if (v, h) == ("milieu", "centre") else f"{v}-{h}" if v != "milieu" else f"milieu-{h}"


def build_context(insp: dict) -> dict:
    """Compact, model-grounded facts about one inspection (also what a VLM provider would receive)."""
    m = insp.get("modules", {})
    size = insp.get("image_size", [1, 1])
    d = m.get("defects", {})
    comp = m.get("components", {})
    ctx = {
        "image": {"file": insp.get("filename"), "size_px": size, "board_type": insp.get("board_type")},
        "verdict": insp.get("verdict", {}),
        "defects": [{"id": f["id"], "type": f["label"], "class": f["class"], "severity": f["severity"],
                     "confidence": f["score"], "region": region(f["center"], size), "box": f["box"]}
                    for f in d.get("findings", [])],
        "components": comp.get("counts", {}),
        "bom": {k: m["bom"][k] for k in ("overall", "rows")} if m.get("bom", {}).get("rows") else None,
        "board": (m.get("identification") or {}).get("identified"),
        "limits": ["détecteur de défauts : ~85 % des défauts trouvés sur stations connues, beaucoup moins sur une "
                   "caméra inconnue sans adaptation", "aucune mesure électrique n'a été faite"],
    }
    return ctx


class LocalProvider:
    name = "local (règles, sans modèle de langage)"

    def answer(self, question: str, ctx: dict) -> dict:
        q = question.lower()
        defects = ctx["defects"]
        m = re.search(r"(?:d[ée]faut|defect|n°|no|#)\s*(\d+)", q)
        if m:
            return self._one_defect(int(m.group(1)), defects)
        if re.search(r"bom|nomenclature|manqu|missing", q):
            return self._bom(ctx)
        if re.search(r"composant|component|r[ée]sistance|condensateur|capacitor|\bic\b|sert|role|rôle|fonction", q):
            return self._components(ctx, q)
        if re.search(r"o[uù]\b|where|zone|r[ée]gion|position", q):
            return self._where(defects)
        if re.search(r"carte|board|mod[èe]le|r[ée]vision|identif", q):
            b = ctx.get("board")
            obs = [f"Carte identifiée : {b['name']} {b.get('revision', '')} ({b['inliers']} correspondances)."] if b else \
                  ["Aucune carte de la bibliothèque ne correspond (ou la bibliothèque est vide)."]
            return self._fmt(obs, ["L'identification compare la géométrie (pistes, pastilles, sérigraphie) aux photos de référence."],
                             ["Vérifier la référence imprimée sur la carte si l'identification est faible."])
        return self._summary(ctx)

    # -- intents ---------------------------------------------------------------------------------
    def _summary(self, ctx: dict) -> dict:
        v = ctx["verdict"]
        defects = ctx["defects"]
        obs = [f"Verdict : {v.get('verdict', '—')} ({v.get('reason', '')})."]
        if defects:
            by: dict[str, int] = {}
            for f in defects:
                by[f["type"]] = by.get(f["type"], 0) + 1
            obs.append("Défauts : " + ", ".join(f"{n} × {t}" for t, n in sorted(by.items(), key=lambda kv: -kv[1])) + ".")
            low = [f for f in defects if f["confidence"] < 0.5]
            if low:
                obs.append(f"{len(low)} détection(s) de confiance < 0,5 : à confirmer.")
        if ctx["components"]:
            obs.append("Composants comptés : " + ", ".join(f"{n} × {CATALOG.get(c, (c,))[0]}" for c, n in ctx["components"].items()) + ".")
        interp = [EFFECT[c] [0].upper() + EFFECT[c][1:] + f" ({LABELS_FR[c]})." for c in
                  dict.fromkeys(f["class"] for f in defects if f["severity"] == "critique")]
        groups: dict[str, list] = {}
        for f in sorted(defects, key=lambda f: ("critique", "majeur", "mineur").index(f["severity"])):
            groups.setdefault(f["class"], []).append(f)
        check = [f"Défaut{'s' if len(fs) > 1 else ''} n°{', '.join(str(f['id']) for f in fs)} ({fs[0]['type']}) : "
                 f"{CHECK.get(c, 'contrôle visuel')}." for c, fs in groups.items()]
        return self._fmt(obs, interp or ["Aucun défaut critique détecté."], check or ["Rien de particulier signalé par les modèles."])

    def _one_defect(self, k: int, defects: list[dict]) -> dict:
        f = next((d for d in defects if d["id"] == k), None)
        if f is None:
            return self._fmt([f"Il n'y a pas de défaut n°{k} (défauts : {', '.join(str(d['id']) for d in defects) or 'aucun'})."], [], [])
        return self._fmt(
            [f"Défaut n°{k} : {f['type']}, gravité {f['severity']}, confiance {f['confidence']:.2f}, zone {f['region']}."],
            [EFFECT.get(f["class"], "").capitalize() + "."],
            [CHECK.get(f["class"], "contrôle visuel") + "."] + (["Confiance faible : vérifier d'abord qu'il s'agit bien d'un défaut."] if f["confidence"] < 0.5 else []))

    def _components(self, ctx: dict, q: str) -> dict:
        if not ctx["components"]:
            return self._fmt(["Aucun composant compté : carte nue, ou détecteur de composants non installé."],
                             [f"{v[0].capitalize()} : {v[2]}" for k, v in CATALOG.items() if k in ("resistor", "capacitor", "ic", "diode")],
                             [])
        lines = [f"{n} × {CATALOG.get(c, (c,))[0]}" for c, n in ctx["components"].items()]
        roles = [f"{CATALOG[c][0].capitalize()} : {CATALOG[c][2]}" for c in ctx["components"] if c in CATALOG]
        return self._fmt(["Composants détectés : " + ", ".join(lines) + "."], roles,
                         ["La fonction exacte d'un circuit intégré dépend de sa référence (marquage) : à lire sur le boîtier ou dans la BOM.",
                          "Les valeurs (ohms, farads) ne se voient pas sur l'image."])

    def _bom(self, ctx: dict) -> dict:
        b = ctx.get("bom")
        if not b:
            return self._fmt(["Aucune BOM n'a été fournie pour cette inspection."], [], ["Importer la BOM (CSV) dans l'onglet BOM."])
        bad = [r for r in b["rows"] if r["status"] in ("manquant", "en trop")]
        obs = [f"Vérification BOM : {b['overall']}."] + [f"{r['label']} : attendu {r['expected']}, détecté {r['detected']} ({r['status']})." for r in bad]
        return self._fmt(obs, ["Un écart de comptage peut venir d'un composant absent, d'un composant non détecté (caché, mal éclairé) ou d'une erreur de BOM."],
                         ["Contrôler visuellement les types en écart ; les valeurs et références ne sont pas vérifiées automatiquement."])

    def _where(self, defects: list[dict]) -> dict:
        if not defects:
            return self._fmt(["Aucun défaut localisé."], [], [])
        zones: dict[str, list] = {}
        for f in defects:
            zones.setdefault(f["region"], []).append(f"n°{f['id']} {f['type']}")
        return self._fmt([f"{z} : {', '.join(v)}" for z, v in zones.items()], [], ["Les boîtes exactes sont dessinées sur l'image."])

    @staticmethod
    def _fmt(obs: list[str], interp: list[str], check: list[str]) -> dict:
        return {"observed": [x for x in obs if x], "interpretation": [x for x in interp if x and x != "."],
                "to_verify": [x for x in check if x]}


class Assistant:
    def __init__(self, provider=None):
        self.provider = provider or LocalProvider()

    def info(self) -> dict:
        return {"available": True, "provider": self.provider.name,
                "vlm": False, "note": "fournisseur VLM à choisir (API Claude ou modèle local) ; interface prête"}

    def ask(self, question: str, insp: dict) -> dict:
        ctx = build_context(insp)
        a = self.provider.answer(question, ctx)
        a["provider"] = self.provider.name
        return a
