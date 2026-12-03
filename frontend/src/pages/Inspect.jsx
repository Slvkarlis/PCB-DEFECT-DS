import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { UploadCloud, FileSpreadsheet, FileCode2, X, ChevronRight, ScanSearch, FileDown, Table2, Plus, Minus, Maximize, Send, ImageOff } from "lucide-react";
import { analyze, ask, EXAMPLES, fileFromUrl, fmt, postBom, verdictTone, VERDICT, boardTypeLabel } from "../api.js";
import { go } from "../App.jsx";

const SEV = { critique: "#ff5d4f", majeur: "#f2a13a", mineur: "#e2c548" };

// ---------------------------------------------------------------------------- form
function FileChip({ icon: I, label, accept, file, setFile, id }) {
  const ref = useRef(null);
  return (
    <div className={`filechip${file ? " has" : ""}`} onClick={() => !file && ref.current.click()} role="button" tabIndex={0}
      onKeyDown={e => (e.key === "Enter" || e.key === " ") && !file && ref.current.click()} aria-label={file ? `${label} : ${file.name}` : `Ajouter ${label}`}>
      <I aria-hidden="true" />
      <span>{file ? file.name : label}</span>
      {file && <button className="x" type="button" aria-label={`Retirer ${label}`} onClick={e => { e.stopPropagation(); setFile(null); ref.current.value = ""; }}><X size={15} /></button>}
      <input ref={ref} id={id} type="file" accept={accept} hidden onChange={e => e.target.files[0] && setFile(e.target.files[0])} />
    </div>
  );
}

function Seg({ value, onChange, options, label }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map(([v, t]) => <button type="button" key={v} aria-pressed={value === v} onClick={() => onChange(v)}>{t}</button>)}
    </div>
  );
}

function InspectForm({ onRun, busy, err, pending }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [btype, setBtype] = useState("auto");
  const [scale, setScale] = useState("auto");
  const [scalev, setScalev] = useState("0.5");
  const [sens, setSens] = useState("standard");
  const [bom, setBom] = useState(null);
  const [gbr, setGbr] = useState(null);
  const [ident, setIdent] = useState(true);
  const [over, setOver] = useState(false);
  const input = useRef(null);

  const pick = f => { setFile(f); setPreview(p => { if (p) URL.revokeObjectURL(p); return URL.createObjectURL(f); }); };

  const run = (opts = {}) => {
    const f = opts.file || file;
    if (!f) return;
    const fd = new FormData();
    fd.append("image", f);
    fd.append("board_type", opts.board_type || btype);
    fd.append("scale", opts.scale || (scale === "custom" ? scalev : scale));
    fd.append("identify", ident);
    fd.append("sensitivity", sens);
    const b = opts.bom !== undefined ? opts.bom : bom, g = opts.gerber !== undefined ? opts.gerber : gbr;
    if (b) fd.append("bom", b);
    if (g) fd.append("gerber", g);
    onRun(fd, opts.preview || preview);
  };

  const loadExample = useCallback(async (ex, autorun) => {
    const f = await fileFromUrl(ex.img);
    const b = ex.bom ? await fileFromUrl(ex.bom) : null, g = ex.gerber ? await fileFromUrl(ex.gerber) : null;
    const url = URL.createObjectURL(f);
    setFile(f); setPreview(url); setBom(b); setGbr(g);
    setBtype(ex.fields.board_type || "auto"); setScale(ex.fields.scale || "auto");
    if (autorun) {
      const fd = new FormData();
      fd.append("image", f); fd.append("board_type", ex.fields.board_type || "auto"); fd.append("scale", ex.fields.scale || "auto");
      fd.append("identify", true); fd.append("sensitivity", "standard");
      if (b) fd.append("bom", b); if (g) fd.append("gerber", g);
      onRun(fd, url);
    }
  }, [onRun]);

  useEffect(() => { if (pending) loadExample(pending, true); }, [pending, loadExample]);

  return (
    <aside className="insp__form" aria-label="Nouvelle inspection">
      <div className="eyebrow">Nouvelle inspection</div>
      <h1 style={{ marginTop: 6 }}>Déposer une photo de carte</h1>
      <div className={`drop${over ? " over" : ""}${preview ? " has" : ""}`} tabIndex={0} role="button" aria-label="Choisir une photo de carte"
        onClick={() => input.current.click()} onKeyDown={e => (e.key === "Enter" || e.key === " ") && input.current.click()}
        onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={e => { e.preventDefault(); setOver(false); e.dataTransfer.files[0] && pick(e.dataTransfer.files[0]); }}>
        {preview ? (<>
          <img src={preview} alt="Aperçu de la photo choisie" />
          <div className="drop__name"><span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{file?.name}</span><span className="num">{file ? `${(file.size / 1e6).toFixed(1)} Mo` : ""}</span></div>
        </>) : (
          <div><UploadCloud aria-hidden="true" /><b>Glisser une photo ici</b>ou cliquer pour choisir · JPG, PNG, BMP, TIFF</div>
        )}
        <input ref={input} type="file" accept="image/*" hidden onChange={e => e.target.files[0] && pick(e.target.files[0])} />
      </div>

      <div className="field" style={{ marginTop: 14 }}>
        <span className="label">Ou analyser une carte de test jamais vue</span>
        <div className="examples">
          {EXAMPLES.map(ex => (
            <button type="button" className="ex" key={ex.id} onClick={() => loadExample(ex, true)} disabled={busy}>
              <img src={ex.img} alt="" /><div><b>{ex.title}</b><span>{ex.sub}</span></div>
            </button>
          ))}
        </div>
      </div>

      <div className="field"><span className="label">Type de carte</span>
        <Seg label="Type de carte" value={btype} onChange={setBtype} options={[["auto", "Auto"], ["bare", "Nue"], ["assembled", "Assemblée"]]} />
      </div>
      <div className="field"><span className="label">Sensibilité (cartes nues)</span>
        <Seg label="Sensibilité" value={sens} onChange={setSens} options={[["standard", "Standard"], ["high", "Haut rappel"]]} />
        <small>{sens === "standard" ? "≈ 90 % des défauts, peu de fausses alarmes." : "Tout ce que voit le modèle, à trier : plus de fausses alarmes."}</small>
      </div>

      <details className="adv">
        <summary><ChevronRight aria-hidden="true" />Échelle, BOM, Gerber, identification</summary>
        <div className="field"><label htmlFor="scale">Échelle (cartes nues)</label>
          <select id="scale" className="select" value={scale} onChange={e => setScale(e.target.value)}>
            <option value="auto">Auto (largeur des pistes)</option>
            <option value="0.5">×0,5 (photo PKU ≈ 3 000 px)</option>
            <option value="1">×1 (DeepPCB, déjà à l'échelle)</option>
            <option value="multi">Multi-échelle (lent)</option>
            <option value="custom">Autre facteur…</option>
          </select>
          {scale === "custom" && <input className="input" type="number" step="0.05" min="0.05" max="4" value={scalev} onChange={e => setScalev(e.target.value)} aria-label="Facteur d'échelle" />}
        </div>
        <div className="field"><span className="label">BOM (optionnel)</span>
          <FileChip icon={FileSpreadsheet} label="Nomenclature CSV" accept=".csv,.txt,text/csv" file={bom} setFile={setBom} id="bomf" /></div>
        <div className="field"><span className="label">Plan Gerber cuivre (carte nue, expérimental)</span>
          <FileChip icon={FileCode2} label="Fichier Gerber" accept=".gbr,.gtl,.gbl,.ger,.art,.pho,.txt" file={gbr} setFile={setGbr} id="gbrf" /></div>
        <label className="check" style={{ marginTop: 10 }}><input type="checkbox" checked={ident} onChange={e => setIdent(e.target.checked)} />Identifier la carte (bibliothèque)</label>
      </details>

      <button className="btn btn--primary btn--lg go" disabled={!file || busy} onClick={() => run()}>
        {busy ? <><span className="spin" style={{ borderColor: "var(--accent-ink)", borderTopColor: "transparent" }} />Analyse en cours…</> : <><ScanSearch aria-hidden="true" />Analyser la carte</>}
      </button>
      {err && <div className="err" role="alert">{err}</div>}
      <p className="note">Le détecteur de défauts a appris sur des cartes nues. Sur une caméra jamais vue, il faut d'abord l'adapter avec 10 à 50 images annotées.</p>
    </aside>
  );
}

// ---------------------------------------------------------------------------- stage
function useFit(boxRef, W, H) {
  const [view, setViewRaw] = useState({ k: 1, x: 0, y: 0, fit: 1, user: false });
  const user = useRef(false);
  const setView = useCallback(u => setViewRaw(v => { const n = typeof u === "function" ? u(v) : u; user.current = n.user; return n; }), []);
  const fit = useCallback(() => {
    const el = boxRef.current; if (!el || !W) return;
    const r = el.getBoundingClientRect(), k = Math.min(r.width / W, r.height / H) * 0.94;
    setView({ k, x: (r.width - W * k) / 2, y: (r.height - H * k) / 2, fit: k, user: false });
  }, [boxRef, W, H, setView]);
  useLayoutEffect(() => { fit(); }, [fit]);
  useEffect(() => {
    const el = boxRef.current; if (!el) return;
    const ro = new ResizeObserver(() => { if (!user.current) fit(); });
    ro.observe(el);
    return () => ro.disconnect();
  }, [boxRef, fit]);
  return [view, setView, fit];
}

function Stage({ r, img, sel, setSel, layers, setLayers }) {
  const box = useRef(null);
  const [W, H] = r.image_size;
  const [view, setView, fit] = useFit(box, W, H);
  const [anim, setAnim] = useState(false);
  const drag = useRef(null);
  const m = r.modules, d = m.defects, c = m.components, gd = m.design_compare, an = m.pcba_anomaly;
  const k = view.k;

  const zoomAt = (f, cx, cy) => setView(v => {
    const nk = Math.min(Math.max(v.k * f, v.fit * 0.5), v.fit * 12);
    const rr = box.current.getBoundingClientRect(); cx ??= rr.width / 2; cy ??= rr.height / 2;
    return { ...v, k: nk, x: cx - (cx - v.x) * nk / v.k, y: cy - (cy - v.y) * nk / v.k, user: true };
  });
  useEffect(() => {
    const el = box.current; if (!el) return;
    const wheel = e => { e.preventDefault(); setAnim(false); const rr = el.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rr.left, e.clientY - rr.top); };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  });
  // a selected finding: centre it and zoom in
  useEffect(() => {
    if (sel == null) return;
    const f = [...(d?.findings || []), ...(gd?.findings || []).map(g => ({ ...g, id: "G" + g.id }))].find(x => x.id === sel);
    if (!f || !box.current) return;
    const rr = box.current.getBoundingClientRect();
    setAnim(true);
    setView(v => {
      const nk = Math.max(v.k, v.fit * 2.4), cx = (f.box[0] + f.box[2]) / 2, cy = (f.box[1] + f.box[3]) / 2;
      return { ...v, k: nk, x: rr.width / 2 - cx * nk, y: rr.height / 2 - cy * nk, user: true };
    });
  }, [sel]); // eslint-disable-line react-hooks/exhaustive-deps

  const nComp = c?.items?.length || 0;
  const toggles = [
    d?.status === "ok" && ["D", "Défauts", "#ff5d4f"],
    gd?.findings && ["G", "Écarts Gerber", "#3fd0c9"],
    c?.status === "ok" && ["C", `Composants (${nComp})`, "#6fb0ff"],
    an?.status === "ok" && ["A", "Carte de chaleur", "#f2a13a"],
    ["L", "Étiquettes", "#c9c9c9"],
  ].filter(Boolean);

  const fs = 13 / k, lw = 1;
  return (
    <section className="stage" aria-label="Photo annotée">
      <div className="stage__bar">
        {toggles.map(([key, t, col]) => (
          <button key={key} className="toggle" aria-pressed={!!layers[key]} style={{ "--c": col }} onClick={() => setLayers(l => ({ ...l, [key]: !l[key] }))}><i />{t}</button>
        ))}
        <span className="stage__info">{d?.status === "ok" ? `échelle ${d.scale_mode} · ${d.tiles} tuile${d.tiles > 1 ? "s" : ""}` : `${W} × ${H} px`}</span>
      </div>
      <div ref={box} className={`viewport${drag.current ? " drag" : ""}`}
        onPointerDown={e => { if (e.button !== 0) return; drag.current = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false }; setAnim(false); e.currentTarget.setPointerCapture(e.pointerId); }}
        onPointerMove={e => { const g = drag.current; if (!g) return; const dx = e.clientX - g.x, dy = e.clientY - g.y; if (Math.abs(dx) + Math.abs(dy) > 3) g.moved = true; setView(v => ({ ...v, x: g.vx + dx, y: g.vy + dy, user: true })); }}
        onPointerUp={() => { drag.current = null; }}>
        <div className="viewport__inner" style={{ width: W, height: H, transform: `translate(${view.x}px, ${view.y}px) scale(${k})`, transition: anim ? "transform 450ms var(--ease-enter)" : "none" }}>
          <img src={img} width={W} height={H} alt={`Photo inspectée : ${r.filename}`} draggable="false" />
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
            {layers.A && an?.status === "ok" && an.map && (() => {
              const n = an.map.length, cw = W / n, ch = H / n, out = [];
              for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
                const v = an.map[y][x]; if (v < 0.7) continue;
                out.push(<rect key={`${x}-${y}`} x={x * cw} y={y * ch} width={cw + 1} height={ch + 1} fill={`rgba(255,${Math.round(200 * Math.max(0, 1.4 - v))},0,${Math.min(0.55, (v - 0.7) * 1.2)})`} />);
              }
              return <g>{out}{(an.regions || []).map(z => <g key={z.id}><rect x={z.box[0]} y={z.box[1]} width={z.box[2] - z.box[0]} height={z.box[3] - z.box[1]} fill="none" stroke="#ff5d4f" strokeWidth={2.5} vectorEffect="non-scaling-stroke" /><text x={z.box[0] + 3 / k} y={z.box[1] - 4 / k} fontSize={fs} fill="#ff5d4f" fontFamily="var(--mono)" fontWeight="600">A{z.id}</text></g>)}</g>;
            })()}
            {layers.C && (c?.items || []).map((it, i) => (
              <g key={i}>
                <rect x={it.box[0]} y={it.box[1]} width={it.box[2] - it.box[0]} height={it.box[3] - it.box[1]} fill="none" stroke="#6fb0ff" strokeWidth={1.6} vectorEffect="non-scaling-stroke" />
                {layers.L && <text x={it.box[0]} y={it.box[1] - 3 / k} fontSize={fs * 0.85} fill="#6fb0ff" fontFamily="var(--font)">{it.label}</text>}
              </g>
            ))}
            {layers.G && (gd?.findings || []).map(f => {
              const col = f.kind === "extra" ? "#3fd0c9" : "#4f9bff", id = "G" + f.id, p = 4 / k;
              return (
                <g key={id} onClick={e => { e.stopPropagation(); setSel(id); }} style={{ cursor: "pointer" }} opacity={sel && sel !== id ? 0.4 : 1}>
                  <rect x={f.box[0] - p} y={f.box[1] - p} width={f.box[2] - f.box[0] + 2 * p} height={f.box[3] - f.box[1] + 2 * p} fill="none" stroke={col} strokeWidth={sel === id ? 3.5 : 2} vectorEffect="non-scaling-stroke" />
                  <text x={f.box[0] - p} y={f.box[1] - p - 4 / k} fontSize={fs} fill={col} fontFamily="var(--mono)" fontWeight="600">{id}</text>
                </g>
              );
            })}
            {layers.D && (d?.findings || []).map((f, i) => {
              const p = 5 / k, x = f.box[0] - p, y = f.box[1] - p, w = f.box[2] - f.box[0] + 2 * p, h = f.box[3] - f.box[1] + 2 * p, col = SEV[f.severity];
              const t = `${f.id} ${f.label} ${fmt(f.score)}`, tw = t.length * fs * 0.6 + 8 / k;
              return (
                <g key={f.id} onClick={e => { e.stopPropagation(); setSel(f.id); }} style={{ cursor: "pointer" }} opacity={sel != null && sel !== f.id ? 0.35 : 1}>
                  <rect x={x} y={y} width={w} height={h} fill={sel === f.id ? `${col}22` : "transparent"} stroke={col} strokeWidth={sel === f.id ? 3.5 : 2.2} vectorEffect="non-scaling-stroke"
                    strokeDasharray={f.haut_rappel ? "6 4" : undefined} className="lbl-in" style={{ "--d": `${i * 90}ms` }} />
                  {layers.L && <g className="lbl-in" style={{ "--d": `${i * 90 + 200}ms` }}>
                    <rect x={x} y={y - fs - 8 / k} width={tw} height={fs + 7 / k} fill={col} rx={2 / k} />
                    <text x={x + 4 / k} y={y - 6 / k} fontSize={fs} fill="#111" fontFamily="var(--mono)" fontWeight="600">{t}</text>
                  </g>}
                </g>
              );
            })}
            {lw && null}
          </svg>
        </div>
        <div className="zoom" onPointerDown={e => e.stopPropagation()}>
          <button onClick={() => { setAnim(true); zoomAt(1.4); }} aria-label="Zoomer"><Plus /></button>
          <button onClick={() => { setAnim(true); zoomAt(1 / 1.4); }} aria-label="Dézoomer"><Minus /></button>
          <button onClick={() => { setAnim(true); setSel(null); fit(); }} aria-label="Ajuster à la fenêtre"><Maximize /></button>
        </div>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------- results
function Bars({ rows, color }) {
  const mx = Math.max(1, ...rows.map(r => r[1]));
  return rows.map(([k, n, sub]) => (
    <div className="bar-row" key={k} title={sub}>
      <span>{k}</span><span className="track"><i style={{ width: `${100 * n / mx}%`, "--c": color }} /></span><span className="n">{n}</span>
    </div>
  ));
}

function BomView({ b }) {
  if (!b) return <p className="muted" style={{ marginTop: 10 }}>Aucune BOM fournie. Importez un CSV (colonnes Designator / Quantity / Type ou Comment).</p>;
  if (b.status === "erreur") return <p className="err">{b.error}</p>;
  if (!b.rows?.length) return <p className="muted" style={{ marginTop: 10 }}><b>{b.overall}</b> — {b.reason}</p>;
  const tone = s => s === "OK" ? "t-ok" : s.startsWith("non") ? "t-na" : "t-crit";
  return (<>
    <div style={{ display: "flex", alignItems: "center", gap: 10, margin: "10px 0 6px" }}>
      <span className={`badge ${b.overall === "CONFORME" ? "t-ok" : "t-warn"}`}>{b.overall}</span>
    </div>
    <table className="table">
      <thead><tr><th>Type</th><th className="r">Attendu</th><th className="r">Détecté</th><th>Statut</th></tr></thead>
      <tbody>{b.rows.map(r => (
        <tr key={r.class || r.label} title={r.note}><td>{r.label}</td><td className="r num">{r.expected}</td><td className="r num">{r.detected}</td><td><span className={`badge ${tone(r.status)}`}>{r.status}</span></td></tr>
      ))}</tbody>
    </table>
    <p className="note">Non vérifiable sur image : {b.not_checkable?.join(", ")}. {b.caveat}</p>
  </>);
}

function Assistant({ r, provider }) {
  const [msgs, setMsgs] = useState([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const end = useRef(null);
  useEffect(() => { setMsgs([]); }, [r.id]);
  useEffect(() => { end.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [msgs]);
  const send = async text => {
    text = (text || "").trim(); if (!text || busy) return;
    setQ(""); setBusy(true); setMsgs(m => [...m, { q: text }]);
    try { const a = await ask(r.id, text); setMsgs(m => [...m, { a }]); }
    catch (e) { setMsgs(m => [...m, { err: e.message }]); }
    finally { setBusy(false); }
  };
  const sec = (t, xs) => xs?.length ? <><h4>{t}</h4><ul>{xs.map((x, i) => <li key={i}>{x}</li>)}</ul></> : null;
  return (<>
    <p className="muted" style={{ fontSize: 13, marginTop: 10 }}>Réponses construites à partir des résultats des modèles. Fournisseur : {provider || "—"}.</p>
    <div className="chips">{["Résume l'inspection", "Explique le défaut n°1", "Où sont les défauts ?", "À quoi servent les composants ?", "Que dit la BOM ?"].map(s =>
      <button className="chip" key={s} onClick={() => send(s)}>{s}</button>)}</div>
    <div className="chat">
      {msgs.map((m, i) => m.q ? <div className="msg q" key={i}>{m.q}</div>
        : m.err ? <div className="msg err" key={i}>{m.err}</div>
        : <div className="msg" key={i}>{sec("Observé par les modèles", m.a.observed)}{sec("Interprétation", m.a.interpretation)}{sec("À vérifier", m.a.to_verify)}</div>)}
      {busy && <div className="msg"><span className="spin" style={{ display: "inline-block", verticalAlign: -3, marginRight: 8 }} />Réflexion…</div>}
      <div ref={end} />
    </div>
    <form className="askbar" onSubmit={e => { e.preventDefault(); send(q); }}>
      <input className="input" value={q} onChange={e => setQ(e.target.value)} placeholder="Poser une question sur cette carte…" aria-label="Question pour l'assistant" />
      <button className="btn btn--primary btn--icon" style={{ width: 42, minHeight: 42 }} aria-label="Envoyer"><Send /></button>
    </form>
  </>);
}

function Results({ r, setR, sel, setSel, info }) {
  const m = r.modules, d = m.defects || {}, c = m.components || {}, v = r.verdict || {}, counts = v.counts || {};
  const tabs = [
    d.status && ["defects", "Défauts", d.findings?.length],
    c.status && ["components", "Composants", c.items?.length],
    ["bom", "BOM", m.bom?.rows?.length ? m.bom.overall === "CONFORME" ? "ok" : "!" : null],
    m.design_compare && ["gerber", "Gerber", m.design_compare.findings?.length],
    m.pcba_anomaly && ["anomaly", "Anomalies", m.pcba_anomaly.regions?.length],
    m.markings && ["markings", "Marquages", m.markings.items?.length],
    m.identification && ["ident", "Identification", null],
    ["assistant", "Assistant", null],
  ].filter(Boolean);
  const first = d.status === "ok" ? "defects" : c.status === "ok" ? "components" : m.design_compare ? "gerber" : tabs[0][0];
  const [tab, setTab] = useState(first);
  useEffect(() => { setTab(first); }, [r.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const bomInput = useRef(null);
  const [bomErr, setBomErr] = useState("");
  const tone = verdictTone(v.verdict);
  const id = m.identification, a = m.pcba_anomaly, gd = m.design_compare, mk = m.markings;

  return (
    <aside className="insp__res" aria-label="Résultat de l'inspection">
      <div className={`verdict t-${tone}`}>
        <div className="eyebrow">Verdict · inspection {r.id}</div>
        <div className="verdict__v">{VERDICT[v.verdict]?.short || v.verdict}</div>
        <div className="verdict__why">{v.reason}</div>
        {v.caveat && <div className="verdict__cav">{v.caveat}</div>}
      </div>
      <div className="kpis">
        <div><b>{d.findings?.length ?? "—"}</b><span>défauts · {counts.critique ?? 0} critiques</span></div>
        <div><b>{c.items?.length ?? "—"}</b><span>composants</span></div>
        <div><b>{fmt(r.timing_s?.total, 1)} s</b><span>carte {boardTypeLabel(r.board_type)}</span></div>
      </div>
      <div className="actions">
        <a className="btn btn--sm" href={`/api/inspections/${r.id}/report.pdf`}><FileDown aria-hidden="true" />Rapport PDF</a>
        <a className="btn btn--sm" href={`/api/inspections/${r.id}/findings.csv`}><Table2 aria-hidden="true" />Export CSV</a>
      </div>
      {(r.notes || []).length > 0 && <div style={{ padding: "0 16px" }}><p className="note">{r.notes.join(" ")}</p></div>}

      <div className="tabs" role="tablist" aria-label="Détails par module">
        {tabs.map(([k, t, n]) => (
          <button key={k} role="tab" aria-selected={tab === k} aria-controls={`tp-${k}`} id={`tb-${k}`} onClick={() => setTab(k)}>
            {t}{n != null && n !== 0 && <span className="n">{n}</span>}
          </button>
        ))}
      </div>
      <div className="tabpanel" role="tabpanel" id={`tp-${tab}`} aria-labelledby={`tb-${tab}`}>
        {tab === "defects" && (d.status !== "ok" ? <p className="muted" style={{ marginTop: 12 }}>{d.reason || d.status}</p> : <>
          {d.findings.length === 0 && <div className="empty"><p>Aucun défaut détecté.</p></div>}
          {d.findings.map(f => (
            <div key={f.id} className={`find${sel === f.id ? " sel" : ""}`} onClick={() => setSel(sel === f.id ? null : f.id)} role="button" tabIndex={0}
              onKeyDown={e => (e.key === "Enter" || e.key === " ") && setSel(f.id)}>
              <span className="id">{String(f.id).padStart(2, "0")}</span>
              <div><b>{f.label}</b><div style={{ display: "flex", gap: 6, marginTop: 4, flexWrap: "wrap" }}>
                <span className={`badge t-${f.severity}`}>{f.severity}</span>
                {f.haut_rappel && <span className="badge t-na">haut rappel</span>}
                {f.to_confirm && !f.haut_rappel && <span className="badge t-na">à confirmer</span>}
              </div></div>
              <div className="score">{fmt(f.score)}<small>confiance</small></div>
            </div>
          ))}
          <p className="note">Gravité = règle métier selon le type : critique coupe ou relie un conducteur, majeur réduit un conducteur ou un trou, mineur est cosmétique. Confiance = score du modèle.</p>
        </>)}

        {tab === "components" && (c.status !== "ok" ? <p className="muted" style={{ marginTop: 12 }}>{c.reason || c.status}</p> : <>
          <div style={{ marginTop: 10 }}><Bars color="var(--comp)" rows={Object.entries(c.counts).sort((x, y) => y[1] - x[1]).map(([k, n]) => [c.catalog?.[k]?.label || k, n, c.catalog?.[k]?.role])} /></div>
          <p className="note">Comptage approximatif : environ 54 % d'erreur relative par type sur le test (petits composants des cartes denses sous-comptés). Survolez une ligne pour le rôle du composant.</p>
        </>)}

        {tab === "bom" && <>
          <BomView b={m.bom} />
          <div style={{ display: "flex", gap: 8, marginTop: 14 }}>
            <input ref={bomInput} type="file" accept=".csv,.txt" hidden onChange={async e => {
              const f = e.target.files[0]; if (!f) return; setBomErr("");
              const fd = new FormData(); fd.append("bom", f);
              try { setR(await postBom(r.id, fd)); } catch (er) { setBomErr(er.message); }
              e.target.value = "";
            }} />
            <button className="btn btn--sm" onClick={() => bomInput.current.click()}><FileSpreadsheet aria-hidden="true" />{m.bom ? "Vérifier une autre BOM" : "Importer une BOM"}</button>
          </div>
          {bomErr && <p className="err">{bomErr}</p>}
        </>}

        {tab === "gerber" && gd && (gd.findings ? <>
          <dl className="kv"><dt>Alignement</dt><dd className="num">ECC {fmt(gd.alignment.ecc, 3)} · {gd.status}</dd><dt>Rotation</dt><dd className="num">{gd.alignment.rotation}°</dd><dt>Accord</dt><dd className="num">{fmt(100 * gd.alignment.pixel_agreement, 1)} %</dd></dl>
          {gd.findings.length === 0 && <p className="muted" style={{ marginTop: 12 }}>Aucun écart au-delà de la tolérance.</p>}
          {gd.findings.map(f => (
            <div key={f.id} className={`find${sel === "G" + f.id ? " sel" : ""}`} onClick={() => setSel("G" + f.id)} role="button" tabIndex={0}>
              <span className="id">G{f.id}</span>
              <div><b>{f.label}</b><small>plan : {f.design_xy_mm.map(x => fmt(x, 1)).join(" × ")} mm</small></div>
              <div className="score">{fmt(f.area_mm2, 2)}<small>mm²</small></div>
            </div>
          ))}
          <p className="note">Expérimental, validé seulement sur des cartes synthétiques : trouve les écarts d'au moins 0,25 mm, rate les plus petits ; la sérigraphie peut créer de fausses alarmes.</p>
        </> : <p className="muted" style={{ marginTop: 12 }}>{gd.reason || gd.error || gd.status}</p>)}

        {tab === "anomaly" && a && (a.status === "ok" ? <>
          <dl className="kv"><dt>Produit reconnu</dt><dd>{a.product}</dd><dt>Score / seuil</dt><dd className="num">{fmt(a.score)} / {fmt(a.threshold)}</dd>
            <dt>Résultat</dt><dd><span className={`badge ${a.anomalous ? "t-crit" : "t-ok"}`}>{a.anomalous ? "anomalie" : "normale"}</span></dd></dl>
          {a.regions?.length > 0 && <table className="table" style={{ marginTop: 12 }}><thead><tr><th>Zone</th><th className="r">Intensité</th><th className="r">Surface</th></tr></thead>
            <tbody>{a.regions.map(z => <tr key={z.id}><td>A{z.id}</td><td className="r num">{fmt(z.peak / a.threshold)} × seuil</td><td className="r num">{fmt(z.area_pct, 1)} %</td></tr>)}</tbody></table>}
          {a.alignment?.applied && <p className="note">Photo redressée sur « {a.alignment.board} » avant l'analyse (rotation {fmt(a.alignment.rotation_deg, 1)}°, échelle {fmt(a.alignment.scale)}).</p>}
          <p className="note">Méthode non supervisée : la carte est comparée aux cartes normales du même produit. La carte de chaleur montre où la photo diffère, pas quel défaut. {a.threshold_rule}</p>
        </> : <p className="muted" style={{ marginTop: 12 }}>{a.reason || a.status}</p>)}

        {tab === "markings" && mk && (mk.status === "ok" ? <>
          <table className="table" style={{ marginTop: 8 }}><thead><tr><th>Composant</th><th>Texte lu</th><th className="r">Confiance</th></tr></thead>
            <tbody>{mk.items.map(it => <tr key={it.component_id}><td>n°{it.component_id}</td><td>{it.readable ? <b>{it.text}</b> : <span className="muted">{it.reason || "illisible"}</span>}</td>
              <td className="r num">{it.lines.length ? fmt(Math.min(...it.lines.map(l => l.conf))) : ""}</td></tr>)}</tbody></table>
          <p className="note">{mk.caveat}. Alphabet : lettres et chiffres seulement.</p>
        </> : <p className="muted" style={{ marginTop: 12 }}>{mk.status}</p>)}

        {tab === "ident" && id && <>
          {id.status !== "ok" ? <p className="muted" style={{ marginTop: 12 }}>{id.status} — {id.hint} <a className="link" href="#/cartes">Ouvrir la bibliothèque</a></p>
            : id.identified ? <div style={{ marginTop: 12 }}><span className="badge t-ok">identifiée</span><p style={{ marginTop: 8, fontSize: 18 }}>{id.identified.name} {id.identified.revision}</p>
              <p className="muted" style={{ fontSize: 13 }}>confiance {id.confidence} · {id.identified.inliers} correspondances</p></div>
            : <p className="muted" style={{ marginTop: 12 }}>Aucune carte connue ne correspond.</p>}
          {id.candidates?.length > 0 && <table className="table" style={{ marginTop: 12 }}><thead><tr><th>Candidat</th><th className="r">Correspondances</th></tr></thead>
            <tbody>{id.candidates.map(x => <tr key={x.id}><td>{x.name} {x.revision}</td><td className="r num">{x.inliers}</td></tr>)}</tbody></table>}
          {id.rule && <p className="note">{id.rule}</p>}
        </>}

        {tab === "assistant" && <Assistant r={r} provider={info?.modules?.assistant?.provider} />}
      </div>
    </aside>
  );
}

// ---------------------------------------------------------------------------- page
export default function Inspect({ info, current, setCurrent }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [preview, setPreview] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [sel, setSel] = useState(null);
  const [layers, setLayers] = useState({ D: true, G: true, C: true, A: true, L: true });
  const r = current && !current.pendingExample ? current : null;
  const pending = current?.pendingExample || null;
  const img = r ? `/api/inspections/${r.id}/image` : null;

  useEffect(() => { setSel(null); setLayers({ D: true, G: true, C: true, A: true, L: (r?.modules?.components?.items?.length || 0) <= 60 }); }, [r?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!busy) return;
    const t0 = performance.now(), t = setInterval(() => setElapsed((performance.now() - t0) / 1000), 100);
    return () => clearInterval(t);
  }, [busy]);

  const onRun = useCallback(async (fd, prev) => {
    setBusy(true); setErr(""); setPreview(prev); setElapsed(0);
    try {
      const res = await analyze(fd);
      const im = new Image(); im.src = `/api/inspections/${res.id}/image`; await im.decode().catch(() => {});
      setCurrent(res);
      history.replaceState(null, "", `#/inspection/${res.id}`);
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }, [setCurrent]);

  const stageEmpty = (
    <section className="stage"><div className="stage__empty"><div>
      <ImageOff aria-hidden="true" style={{ display: "none" }} />
      <ScanSearch aria-hidden="true" />
      <h2>Aucune carte inspectée</h2>
      <p>Déposez une photo à gauche, ou choisissez une carte de test jamais vue. Le résultat s'affiche ici, annoté.</p>
    </div></div></section>
  );

  // narrow screens: the result comes first, the form moves below it
  useEffect(() => { if ((busy || r) && matchMedia("(max-width: 1080px)").matches) scrollTo({ top: 0, behavior: "smooth" }); }, [busy, r?.id]);

  return (
    <div className={`insp${busy || r ? " insp--has" : ""}`}>
      <InspectForm onRun={onRun} busy={busy} err={err} pending={pending} />
      {busy ? (
        <section className="stage" aria-live="polite">
          <div className="busy"><span className="spin" />Analyse en cours · <span className="num">{fmt(elapsed, 1)} s</span></div>
          <div className="viewport" style={{ display: "grid", placeItems: "center", cursor: "default" }}>
            {preview && <img src={preview} alt="Photo en cours d'analyse" style={{ maxWidth: "94%", maxHeight: "94%", objectFit: "contain", opacity: .75 }} />}
            <div className="scan" />
          </div>
        </section>
      ) : r ? <Stage key={r.id} r={r} img={img} sel={sel} setSel={setSel} layers={layers} setLayers={setLayers} /> : stageEmpty}
      {r ? <Results r={r} setR={setCurrent} sel={sel} setSel={setSel} info={info} /> : (
        <aside className="insp__res"><div className="empty" style={{ flex: 1 }}>
          <p style={{ maxWidth: "30ch" }}>Le verdict, les défauts, les composants, la BOM et l'assistant apparaîtront ici.</p>
          <button className="btn btn--sm" onClick={() => go("historique")}>Rouvrir une inspection passée</button>
        </div></aside>
      )}
    </div>
  );
}
