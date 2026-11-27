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
  - ClaudeProvider (optional, OFF by default): Claude (vision) receives the same context plus the photo
    and must keep the same three-part structure (enforced with a JSON schema). It is used only when
    PCB_ASSISTANT=claude is set AND the `anthropic` package and credentials are present: nothing leaves
    the PC otherwise (D-P16). Any API failure falls back to the local answer, flagged as such.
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
        "markings": [{"component": it["component_id"], "text": it["text"]} for it in m.get("markings", {}).get("items", []) if it.get("readable")],
        "pcba_anomaly": ({k: m["pcba_anomaly"].get(k) for k in ("product", "score", "threshold", "anomalous")}
                         | {"zones": [{"id": f"A{z['id']}", "region": region([(z['box'][0] + z['box'][2]) / 2, (z['box'][1] + z['box'][3]) / 2], size),
                                       "intensity_x_threshold": round(z["peak"] / m["pcba_anomaly"]["threshold"], 2)}
                                      for z in m["pcba_anomaly"].get("regions", [])]}
                         if m.get("pcba_anomaly", {}).get("status") == "ok" else None),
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
        an = ctx.get("pcba_anomaly")
        if an:
            obs.append(f"Anomalies (produit {an['product']}) : score {an['score']:.2f} pour un seuil de {an['threshold']:.2f} → "
                       + (f"{len(an['zones'])} zone(s) anormale(s) : " + ", ".join(f"{z['id']} ({z['region']})" for z in an["zones"]) + "."
                          if an["anomalous"] else "rien d'anormal."))
        if ctx["components"]:
            obs.append("Composants comptés : " + ", ".join(f"{n} × {CATALOG.get(c, (c,))[0]}" for c, n in ctx["components"].items()) + ".")
        interp = [EFFECT[c] [0].upper() + EFFECT[c][1:] + f" ({LABELS_FR[c]})." for c in
                  dict.fromkeys(f["class"] for f in defects if f["severity"] == "critique")]
        groups: dict[str, list] = {}
        for f in sorted(defects, key=lambda f: ("critique", "majeur", "mineur").index(f["severity"])):
            groups.setdefault(f["class"], []).append(f)
        check = [f"Défaut{'s' if len(fs) > 1 else ''} n°{', '.join(str(f['id']) for f in fs)} ({fs[0]['type']}) : "
                 f"{CHECK.get(c, 'contrôle visuel')}." for c, fs in groups.items()]
        if an and an["anomalous"]:
            interp.append("Une zone anormale diffère des cartes normales du même produit (composant manquant, déplacé, abîmé, "
                          "brûlure, rayure…) : le modèle non supervisé ne dit pas lequel.")
            check.append("Regarder les zones " + ", ".join(z["id"] for z in an["zones"]) + " sur l'image (cadres rouges) et comparer à une carte bonne.")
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
                         ([f"Marquages lus (expérimental, à vérifier) : " + ", ".join(f"n°{x['component']} « {x['text']} »" for x in ctx.get("markings") or []) + "."]
                          if ctx.get("markings") else []) +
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


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"observed": {"type": "array", "items": {"type": "string"}},
                   "interpretation": {"type": "array", "items": {"type": "string"}},
                   "to_verify": {"type": "array", "items": {"type": "string"}}},
    "required": ["observed", "interpretation", "to_verify"],
    "additionalProperties": False,
}

CLAUDE_SYSTEM = """Tu es l'assistant d'une station d'inspection de cartes électroniques (PCB). Tu réponds en français,
à UNE question sur UNE inspection, à partir de deux sources : (1) le contexte JSON produit par les détecteurs
(défauts, composants, BOM, carte identifiée, limites), qui est la référence ; (2) la photo de la carte.

Règles :
- "observed" : uniquement ce que les détecteurs ont mesuré (cite le n° du défaut, sa confiance, sa zone) ou ce qui
  est clairement visible sur la photo ; dans ce dernier cas commence la phrase par "Sur la photo :". N'invente
  aucun défaut ni composant absent du contexte et non visible.
- "interpretation" : ce que cela signifie habituellement (connaissance générale en électronique), formulé au conditionnel.
- "to_verify" : ce que seule une vérification électrique ou visuelle par une personne peut confirmer
  (continuité, court-circuit, valeur, polarité, référence exacte).
- Aucune conclusion électrique n'est certaine sans mesure : ne l'affirme jamais.
- Phrases courtes ; 1 à 5 éléments par partie."""


class ClaudeProvider:
    """Claude with vision. Off unless PCB_ASSISTANT=claude; see the module docstring."""
    name = "Claude (vision) + contexte des détecteurs"
    MODEL = "claude-opus-5-5"

    def __init__(self, client=None):
        self._client = client

    @staticmethod
    def status() -> tuple[bool, str]:
        import importlib.util
        import os
        if os.environ.get("PCB_ASSISTANT", "").lower() != "claude":
            return False, "désactivé (PCB_ASSISTANT=claude pour l'activer ; la photo est alors envoyée à l'API Claude)"
        if importlib.util.find_spec("anthropic") is None:
            return False, "paquet `anthropic` non installé (pip install anthropic)"
        return True, "actif"

    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def answer(self, question: str, ctx: dict, image_jpeg: bytes | None = None) -> dict:
        import base64
        import json
        content = []
        if image_jpeg:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.standard_b64encode(image_jpeg).decode()}})
        content.append({"type": "text", "text": "Contexte des détecteurs (JSON) :\n" + json.dumps(ctx, ensure_ascii=False)
                        + "\n\nQuestion : " + question})
        r = self.client().beta.messages.create(
            model=self.MODEL, max_tokens=16000, system=CLAUDE_SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if r.stop_reason == "refusal":
            raise RuntimeError("réponse refusée par le modèle")
        text = next(b.text for b in r.content if b.type == "text")
        a = json.loads(text)
        return {k: [str(x) for x in a.get(k, [])][:8] for k in ("observed", "interpretation", "to_verify")}


class Assistant:
    def __init__(self, provider=None):
        self.local = LocalProvider()
        if provider is None:
            ok, self.remote_status = ClaudeProvider.status()
            provider = ClaudeProvider() if ok else None
        else:
            self.remote_status = "fourni"
        self.remote = provider if not isinstance(provider, LocalProvider) else None

    @property
    def provider(self):
        return self.remote or self.local

    def info(self) -> dict:
        return {"available": True, "provider": self.provider.name, "vlm": self.remote is not None,
                "note": "Claude (vision) : " + self.remote_status}

    def ask(self, question: str, insp: dict, image_jpeg: bytes | None = None) -> dict:
        ctx = build_context(insp)
        if self.remote is not None:
            try:
                a = self.remote.answer(question, ctx, image_jpeg)
                a["provider"] = self.remote.name
                return a
            except Exception as e:  # network, quota, refusal, bad JSON -> grounded local answer
                a = self.local.answer(question, ctx)
                a["provider"] = f"{self.local.name} (Claude indisponible : {type(e).__name__})"
                return a
        a = self.local.answer(question, ctx)
        a["provider"] = self.local.name
        return a
