import { useEffect, useState } from "react";
import { getStats, fmt, pct } from "../api.js";

const VCOL = { "NON CONFORME": "var(--crit)", "À VÉRIFIER": "var(--warn)", "CONFORME": "var(--ok)" };

function Bars({ obj, color }) {
  const e = Object.entries(obj || {}).sort((a, b) => b[1] - a[1]);
  if (!e.length) return <p className="muted">Pas encore de données.</p>;
  const mx = Math.max(...e.map(x => x[1]));
  return e.map(([k, n]) => (
    <div className="bar-row" key={k}><span>{k}</span><span className="track"><i style={{ width: `${100 * n / mx}%`, "--c": color }} /></span><span className="n">{n}</span></div>
  ));
}

function Donut({ data }) {
  const e = Object.entries(data || {}), tot = e.reduce((s, x) => s + x[1], 0) || 1;
  let acc = 0;
  const R = 52, C = 2 * Math.PI * R;
  return (
    <div className="donut">
      <svg width="150" height="150" viewBox="0 0 150 150" role="img" aria-label="Répartition des verdicts">
        <circle cx="75" cy="75" r={R} fill="none" stroke="var(--surface-2)" strokeWidth="18" />
        {e.map(([k, n]) => {
          const len = C * n / tot, el = <circle key={k} cx="75" cy="75" r={R} fill="none" stroke={VCOL[k] || "var(--na)"} strokeWidth="18"
            strokeDasharray={`${len} ${C - len}`} strokeDashoffset={-acc} transform="rotate(-90 75 75)" />;
          acc += len; return el;
        })}
        <text x="75" y="72" textAnchor="middle" fill="var(--ink)" fontFamily="var(--mono)" fontSize="26">{tot}</text>
        <text x="75" y="92" textAnchor="middle" fill="var(--muted)" fontSize="11">inspections</text>
      </svg>
      <div className="legend">{e.map(([k, n]) => <div key={k}><i style={{ "--c": VCOL[k] || "var(--na)" }} />{k}<b>{n}</b></div>)}</div>
    </div>
  );
}

export default function Dashboard() {
  const [s, setS] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => { getStats().then(setS).catch(e => setErr(e.message)); }, []);
  const mx = Math.max(1, ...(s?.by_day || []).map(d => d.n));
  return (
    <div className="wrap" style={{ paddingBottom: 60 }}>
      <div className="page-head">
        <div><h1>Tableau de bord qualité</h1><p>Ce que les modèles ont signalé sur les cartes inspectées sur ce poste. Ce ne sont pas des mesures de précision des modèles.</p></div>
      </div>
      {err && <p className="err">{err}</p>}
      {s && <>
        <div className="stats">
          <div className="stat"><span className="eyebrow">Inspections</span><b>{s.inspections}</b><span>dont {s.by_verdict?.["NON CONFORME"] ?? 0} non conformes</span></div>
          <div className="stat"><span className="eyebrow">Taux de rejet</span><b style={{ color: "var(--crit)" }}>{s.reject_rate == null ? "—" : pct(s.reject_rate)}</b><span>cartes non conformes</span></div>
          <div className="stat"><span className="eyebrow">Défauts par carte</span><b>{fmt(s.defects_per_board, 1)}</b><span>{s.defects} défauts au total</span></div>
          <div className="stat"><span className="eyebrow">Temps moyen</span><b>{fmt(s.mean_seconds, 1)} s</b><span>par carte, sur CPU · confiance moyenne {fmt(s.mean_defect_confidence)}</span></div>
        </div>
        <div className="dash-grid">
          <div className="panel"><div className="panel__head"><h2>Verdicts</h2></div><div className="panel__body"><Donut data={s.by_verdict} /></div></div>
          <div className="panel"><div className="panel__head"><h2>Inspections par jour</h2><span className="muted" style={{ marginLeft: "auto", fontSize: 12.5 }}><span className="sev-dot" style={{ "--t": "var(--crit)" }} />non conformes</span></div>
            <div className="panel__body">{s.by_day?.length ? <>
              <div className="days">{s.by_day.map(d => (
                <div key={d.day} title={`${d.day} : ${d.n} inspection(s), ${d.rejected} non conforme(s)`}>
                  <span className="bad" style={{ height: `${100 * d.rejected / mx}%` }} /><span className="ok" style={{ height: `${100 * (d.n - d.rejected) / mx}%` }} />
                </div>))}</div>
              <div className="muted num" style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginTop: 8 }}><span>{s.by_day[0].day}</span><span>{s.by_day.at(-1).day}</span></div>
            </> : <p className="muted">Pas encore de données.</p>}</div></div>
          <div className="panel"><div className="panel__head"><h2>Défauts par type</h2></div><div className="panel__body"><Bars obj={s.defect_types} color="var(--crit)" /></div></div>
          <div className="panel"><div className="panel__head"><h2>Composants par type</h2></div><div className="panel__body"><Bars obj={s.component_types} color="var(--comp)" /></div></div>
          {s.by_board?.length > 0 && <div className="panel"><div className="panel__head"><h2>Par modèle de carte</h2></div><div className="panel__body"><Bars obj={Object.fromEntries(s.by_board.map(b => [b.board, b.n]))} color="var(--accent)" /></div></div>}
        </div>
      </>}
    </div>
  );
}
