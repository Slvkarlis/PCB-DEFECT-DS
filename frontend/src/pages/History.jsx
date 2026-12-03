import { useEffect, useMemo, useState } from "react";
import { Download, Trash2, Search, History as HistoryIcon } from "lucide-react";
import { listInspections, deleteInspection, fmt, verdictTone, VERDICT, boardTypeLabel } from "../api.js";

const FILTERS = [["all", "Toutes"], ["NON CONFORME", "Non conformes"], ["À VÉRIFIER", "À vérifier"], ["CONFORME", "Conformes"]];

export default function History() {
  const [rows, setRows] = useState(null);
  const [err, setErr] = useState("");
  const [q, setQ] = useState("");
  const [f, setF] = useState("all");
  const load = () => listInspections().then(setRows).catch(e => setErr(e.message));
  useEffect(() => { load(); }, []);
  const shown = useMemo(() => (rows || []).filter(r =>
    (f === "all" || r.verdict === f) && (!q || `${r.filename} ${r.id} ${r.board_id || ""}`.toLowerCase().includes(q.toLowerCase()))), [rows, q, f]);

  return (
    <div className="wrap">
      <div className="page-head">
        <div><h1>Historique des inspections</h1><p>Chaque analyse est conservée avec sa photo, son résultat complet et son rapport.</p></div>
        <div className="page-head__actions"><a className="btn" href="/api/export.csv"><Download aria-hidden="true" />Exporter tout en CSV</a></div>
      </div>
      <div className="toolbar">
        <div style={{ position: "relative", flex: "1 1 260px", maxWidth: 340 }}>
          <Search size={16} style={{ position: "absolute", left: 12, top: 13, color: "var(--muted)" }} aria-hidden="true" />
          <input className="input" style={{ paddingLeft: 36 }} placeholder="Chercher un fichier, un numéro…" value={q} onChange={e => setQ(e.target.value)} aria-label="Chercher dans l'historique" />
        </div>
        <div className="seg" role="group" aria-label="Filtrer par verdict" style={{ flex: "0 1 auto" }}>
          {FILTERS.map(([v, t]) => <button key={v} aria-pressed={f === v} onClick={() => setF(v)}>{t}</button>)}
        </div>
        <span className="muted num" style={{ marginLeft: "auto", fontSize: 13 }}>{rows ? `${shown.length} / ${rows.length}` : ""}</span>
      </div>
      {err && <p className="err">{err}</p>}
      <div className="panel tablewrap" style={{ marginBottom: 60 }}>
        {rows && shown.length === 0 ? <div className="empty"><HistoryIcon aria-hidden="true" /><p>{rows.length ? "Aucune inspection ne correspond." : "Aucune inspection pour l'instant."}</p></div> : (
          <table className="table">
            <thead><tr><th></th><th>Date</th><th>Fichier</th><th>Carte</th><th>Verdict</th><th className="r">Défauts</th><th className="r">Critiques</th><th className="r">Composants</th><th>BOM</th><th className="r">Temps</th><th></th></tr></thead>
            <tbody>{shown.map(r => (
              <tr key={r.id} className="click" onClick={() => { location.hash = `#/inspection/${r.id}`; }}>
                <td><img className="hist-thumb" src={`/api/inspections/${r.id}/annotated.jpg`} alt="" loading="lazy" /></td>
                <td className="num" style={{ whiteSpace: "nowrap", fontSize: 13 }}>{r.created_at.replace("T", " ").slice(0, 16)}</td>
                <td style={{ maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}><a href={`#/inspection/${r.id}`} onClick={e => e.stopPropagation()} style={{ textDecoration: "none" }}>{r.filename}</a></td>
                <td>{boardTypeLabel(r.board_type)}{r.board_id ? ` · ${r.board_id}` : ""}</td>
                <td><span className={`badge t-${verdictTone(r.verdict)}`}>{VERDICT[r.verdict]?.short || r.verdict}</span></td>
                <td className="r num">{r.n_defects}</td>
                <td className="r num" style={{ color: r.n_critical ? "var(--crit)" : undefined }}>{r.n_critical}</td>
                <td className="r num">{r.n_components}</td>
                <td>{r.bom_status || "—"}</td>
                <td className="r num">{fmt(r.seconds, 1)} s</td>
                <td><button className="btn btn--ghost btn--icon" aria-label={`Supprimer l'inspection ${r.filename}`} onClick={async e => {
                  e.stopPropagation();
                  if (!confirm(`Supprimer l'inspection de ${r.filename} ?`)) return;
                  await deleteInspection(r.id); load();
                }}><Trash2 size={16} /></button></td>
              </tr>
            ))}</tbody>
          </table>
        )}
      </div>
    </div>
  );
}
