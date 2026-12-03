import { CircuitBoard, Cpu, ListChecks, Fingerprint, Radar, ScanText, MessageSquareText, FileDiff } from "lucide-react";

// One entry per platform module; `key` is the module's key in /api/info.
export const MODULES = [
  { key: "defects", title: "Défauts de carte nue", icon: CircuitBoard,
    short: "Coupures, courts-circuits, morsures, éperons, cuivre en trop, trous : 11 types.",
    method: "YOLO26s (E013) par tuiles de 640 px, ONNX sur CPU. Modèle inchangé, résultats du rapport partie 1." },
  { key: "components", title: "Composants", icon: Cpu,
    short: "Détecte et compte 19 types de composants sur une carte assemblée.",
    method: "YOLO11m (C04) entraîné à part sur RF100 printed-circuit-board, 1 280 px, ONNX." },
  { key: "bom", title: "Vérification BOM", icon: ListChecks,
    short: "Compare le comptage par type à la nomenclature fournie en CSV.",
    method: "Comptage par type contre la BOM (colonnes Designator / Quantity / Type ou Comment)." },
  { key: "identification", title: "Identification de carte", icon: Fingerprint,
    short: "Reconnaît un modèle de carte de la bibliothèque, même tourné ou réduit.",
    method: "Correspondances ORB et vérification géométrique RANSAC." },
  { key: "pcba_anomaly", title: "Anomalies PCBA", icon: Radar,
    short: "Repère ce qui diffère des cartes normales du même produit.",
    method: "PatchCore non supervisé (WideResNet50, coreset 1 %), par produit connu (VisA pcb1 à pcb4)." },
  { key: "markings", title: "Marquages (OCR)", icon: ScanText,
    short: "Lit le texte imprimé sur les circuits intégrés détectés. Expérimental.",
    method: "PP-OCRv3 et CRNN (OpenCV DNN), 4 orientations." },
  { key: "design_compare", title: "Comparaison Gerber", icon: FileDiff,
    short: "Compare la photo d'une carte nue à son plan de cuivre. Expérimental.",
    method: "Gerber RS-274X rendu par nos soins, alignement ECC, différence avec tolérance." },
  { key: "assistant", title: "Assistant", icon: MessageSquareText,
    short: "Répond aux questions sur l'inspection à partir des résultats des modèles.",
    method: "Réponses séparées en observé, interprétation et à vérifier." },
];

function detail(x) {
  if (!x) return "";
  return x.reason || x.provider || (x.boards != null ? `${x.boards} carte(s) en bibliothèque` : "") || x.model || "";
}

export default function Modules({ info }) {
  const m = info?.modules || {};
  return (
    <div className="wrap">
      <div className="page-head">
        <div><h1>Modules de la plateforme</h1><p>Ce que fait chaque module, avec quelle méthode, et s'il est installé sur ce poste.</p></div>
      </div>
      <div className="mod-list">
        {MODULES.map(({ key, title, icon: I, short, method }) => {
          const x = m[key];
          const on = !!x?.available;
          return (
            <article className="mod-row" key={key}>
              <span className="mod__icon" style={on ? undefined : { background: "var(--surface-2)", color: "var(--muted)" }}><I aria-hidden="true" /></span>
              <div>
                <h3>{title}</h3>
                <span className={`badge ${on ? "t-ok" : "t-na"}`} style={{ marginTop: 8 }}>{info ? (on ? "disponible" : "indisponible") : "…"}</span>
                {x?.experimental && <span className="badge t-warn" style={{ marginTop: 8, marginLeft: 6 }}>expérimental</span>}
              </div>
              <div><p>{short}</p><p className="muted" style={{ fontSize: 13, marginTop: 6 }}>{method}</p></div>
              <div className="detail">{detail(x)}</div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
