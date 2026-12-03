import { useEffect, useRef, useState } from "react";
import { ArrowRight, ScanSearch, Pause, Play } from "lucide-react";
import demo from "../heroDemo.json";
import { EXAMPLES, fmt, getStats, listInspections, verdictTone, VERDICT, boardTypeLabel } from "../api.js";
import { useLiquidType } from "../liquid.js";
import { MODULES } from "./Modules.jsx";

const SEV = { critique: "var(--crit)", majeur: "var(--warn)", mineur: "var(--minor)" };

// The hero's window: the real result of a never-seen DeepPCB test board, replayed as a loop —
// a scan sweep, then each detection drawn in turn, then a hold on the finished picture.
function HeroWindow() {
  const [step, setStep] = useState(demo.findings.length); // seeded on the finished picture
  const [paused, setPaused] = useState(matchMedia("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    if (paused) { setStep(demo.findings.length); return; }
    let i = -1, t;
    const n = demo.findings.length;
    const run = () => {
      i += 1;
      if (i > n + 4) i = -1;               // the last beats hold the finished picture
      setStep(Math.min(i, n));
      t = setTimeout(run, i < 0 ? 900 : 420);
    };
    t = setTimeout(run, 1200);
    return () => clearTimeout(t);
  }, [paused]);
  const [W, H] = demo.size;
  const shown = demo.findings.slice(0, Math.max(0, step));
  const crit = shown.filter(f => f.severity === "critique").length;
  return (
    <div className="window" aria-label="Exemple : résultat réel d'une carte de test jamais vue">
      <div className="window__bar">
        <span className="dots"><i /><i /><i /></span>
        <span className="mono">12100000_test.jpg · 640 × 640 px</span>
        <button className="btn btn--ghost btn--icon" style={{ marginLeft: "auto", width: 30, minHeight: 30 }} onClick={() => setPaused(p => !p)}
          aria-label={paused ? "Lire l'animation" : "Mettre l'animation en pause"}>{paused ? <Play /> : <Pause />}</button>
      </div>
      <div className="window__body">
        <div className="demo-stage">
          <img src={demo.image} alt="Photo binaire d'une carte nue du jeu de test DeepPCB" />
          <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
            {step <= 0 && !paused && <rect x="0" width={W} height="3" fill="var(--accent-hi)"><animate attributeName="y" from="0" to={H} dur="0.9s" repeatCount="1" /></rect>}
            {shown.map(f => {
              const [x1, y1, x2, y2] = f.box, p = 6;
              return (
                <g key={f.id}>
                  <rect x={x1 - p} y={y1 - p} width={x2 - x1 + 2 * p} height={y2 - y1 + 2 * p} fill="none" stroke={SEV[f.severity]} strokeWidth="3"
                    className="box-draw" style={{ "--len": 2 * (x2 - x1 + y2 - y1 + 4 * p) }} />
                  <rect x={x1 - p} y={y1 - p - 20} width="22" height="18" fill={SEV[f.severity]} className="lbl-in" />
                  <text x={x1 - p + 11} y={y1 - p - 6} textAnchor="middle" fontSize="12" fontFamily="var(--mono)" fill="#111" fontWeight="600" className="lbl-in">{f.id}</text>
                </g>
              );
            })}
          </svg>
          <div className="float-card">
            <div className="eyebrow">Carte jamais vue à l'entraînement</div>
            <div style={{ marginTop: 6 }}><b>{shown.length}</b> défauts trouvés · <b>{crit}</b> critiques</div>
          </div>
        </div>
        <div className="demo-side">
          <div className="demo-verdict"><div className="eyebrow">Verdict</div><b>{step > 0 ? "Non conforme" : "Analyse…"}</b></div>
          <div className="demo-list">
            {demo.findings.map(f => (
              <div key={f.id} className={`demo-row${f.id <= step ? " on" : ""}`}>
                <span className="num">{String(f.id).padStart(2, "0")}</span>
                <span><span className="sev-dot" style={{ "--t": SEV[f.severity] }} />{f.label}</span>
                <span className="num">{fmt(f.score)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}


/* copper traces printed on the paper around the hero, with three signal pulses */
const TRACES = [
  "M1440 70 H1236 L1196 110 H1010 L982 82 H880",
  "M1440 150 H1330 L1290 190 V300 L1318 328 H1440",
  "M760 0 V34 L792 66 H930",
  "M0 812 H150 L190 852 H420 L452 820 H600",
  "M0 870 H260 L282 848",
  "M1440 760 H1340 L1300 800 V900",
  "M640 900 V866 L672 834 H760",
];
const VIAS = [[880, 82], [930, 66], [600, 820], [282, 848], [760, 834], [1318, 328]];
function TraceArt() {
  return (
    <div className="hero-traces" aria-hidden="true">
      <svg viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
        <defs><pattern id="silk" width="24" height="24" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" className="dots" /></pattern></defs>
        <rect width="1440" height="900" fill="url(#silk)" />
        {TRACES.map((d, i) => <path key={i} d={d} className="t" />)}
        <rect x="1352" y="214" width="34" height="18" className="pad" /><rect x="1352" y="244" width="34" height="18" className="pad" />
        
        {VIAS.map(([x, y], i) => <circle key={i} cx={x} cy={y} r="5" className="v" />)}
        <path d={TRACES[0]} className="p" style={{ "--d": "1.2s" }} />
        <path d={TRACES[3]} className="p" style={{ "--d": "2.4s" }} />
        <path d={TRACES[1]} className="p" style={{ "--d": "3.3s" }} />
      </svg>
      {/* bare-board scans rendered as copper on solder mask */}
      <svg width="0" height="0" style={{ position: "absolute" }}>
        <filter id="pcb-duotone" colorInterpolationFilters="sRGB">
          <feColorMatrix type="saturate" values="0" />
          <feComponentTransfer>
            <feFuncR type="table" tableValues="0.86 0.05" /><feFuncG type="table" tableValues="0.85 0.22" /><feFuncB type="table" tableValues="0.78 0.14" />
          </feComponentTransfer>
        </filter>
      </svg>
    </div>
  );
}

export default function Home({ info, onExample }) {
  const h1 = useRef(null);
  useLiquidType(h1);
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  useEffect(() => {
    getStats().then(setStats).catch(() => {});
    listInspections(4).then(setRecent).catch(() => {});
  }, []);
  const m = info?.modules || {};
  const nDefect = m.defects?.classes?.length ?? 11;
  const nComp = m.components?.classes?.length ?? 19;

  return (
    <>
      <div className="wrap hero-zone">
        <TraceArt />
        <section className="hero" aria-labelledby="hero-h">
          <div>
            <div className="hero__notice" data-in style={{ animationDelay: "0ms" }}><i />Inspection de circuits imprimés sur CPU, sans GPU</div>
            <h1 id="hero-h" ref={h1} data-in style={{ animationDelay: "60ms" }}>Inspectez un circuit imprimé à partir d'<em>une seule photo</em>.</h1>
            <p className="hero__lead" data-in style={{ animationDelay: "420ms" }}>
              Défauts des cartes nues, composants des cartes assemblées, vérification de la BOM et du plan Gerber.
              Chaque résultat affiche sa fiabilité mesurée et ses limites.
            </p>
            <div className="hero__actions" data-in style={{ animationDelay: "480ms" }}>
              <a className="btn btn--primary btn--lg" href="#/inspection"><ScanSearch aria-hidden="true" />Lancer une inspection<ArrowRight className="arrow" aria-hidden="true" /></a>
              <button className="btn btn--lg" onClick={() => onExample(EXAMPLES[0])}>Tester une carte jamais vue</button>
            </div>
            <div className="hero__facts" data-in style={{ animationDelay: "540ms" }}>
              <div><b>85 %</b><span>des défauts trouvés sur<br />des cartes jamais vues</span></div>
              <div><b>{nDefect} + {nComp}</b><span>types de défauts<br />et de composants</span></div>
              <div><b>{stats?.mean_seconds != null ? `${fmt(stats.mean_seconds, 1)} s` : "—"}</b><span>temps moyen par carte,<br />mesuré sur ce poste</span></div>
            </div>
          </div>
          <HeroWindow />
        </section>
      </div>

      <section className="section">
        <div className="wrap">
          <div className="section__head">
            <h2>Huit modules lisent la même photo.</h2>
            <p>Les modules absents de ce poste le disent, avec la raison : rien n'est caché pendant une démonstration.</p>
          </div>
          <div className="mod-grid">
            {MODULES.map(({ key, title, icon: I, short }) => {
              const on = key === "bom" ? !!m.bom?.available : !!m[key]?.available;
              return (
                <a className={`mod${on ? "" : " off"}`} key={key} href="#/modules">
                  <span className="mod__icon"><I aria-hidden="true" /></span>
                  <h3>{title}</h3>
                  <p>{short}</p>
                  <span className={`badge ${on ? "t-ok" : "t-na"}`}>{info ? (on ? "actif sur ce poste" : "modèle absent") : "…"}</span>
                </a>
              );
            })}
          </div>
        </div>
      </section>

      {recent.length > 0 && (
        <section className="section">
          <div className="wrap">
            <div className="section__head">
              <h2>Dernières inspections</h2>
              <a className="btn" href="#/historique">Voir tout l'historique<ArrowRight className="arrow" aria-hidden="true" /></a>
            </div>
            <div className="recent">
              {recent.map(r => (
                <a key={r.id} href={`#/inspection/${r.id}`}>
                  <div className="thumb"><img src={`/api/inspections/${r.id}/annotated.jpg`} alt={`Inspection de ${r.filename}`} loading="lazy" /></div>
                  <div className="meta">
                    <b>{r.filename}</b>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <span className={`badge t-${verdictTone(r.verdict)}`}>{VERDICT[r.verdict]?.short || r.verdict}</span>
                      <span className="muted" style={{ fontSize: 12.5 }}>carte {boardTypeLabel(r.board_type)}</span>
                    </div>
                  </div>
                </a>
              ))}
            </div>
          </div>
        </section>
      )}
      <footer className="wrap" style={{ padding: "28px 0 40px", borderTop: "1px solid var(--line)", color: "var(--muted)", fontSize: 13 }}>
        PCB Intelligence · images d'exemple : DeepPCB (MIT), RF100 printed-circuit-board (CC BY 4.0), carte Gerber synthétique.
      </footer>
    </>
  );
}
