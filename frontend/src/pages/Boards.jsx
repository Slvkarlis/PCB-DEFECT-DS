import { useEffect, useRef, useState } from "react";
import { Layers, Trash2, UploadCloud, FileSpreadsheet, Plus } from "lucide-react";
import { listBoards, addBoard, deleteBoard, boardTypeLabel } from "../api.js";

export default function Boards({ onChange }) {
  const [boards, setBoards] = useState(null);
  const [img, setImg] = useState(null);
  const [prev, setPrev] = useState(null);
  const [name, setName] = useState("");
  const [rev, setRev] = useState("");
  const [typ, setTyp] = useState("");
  const [notes, setNotes] = useState("");
  const [bom, setBom] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const imgIn = useRef(null), bomIn = useRef(null);
  const load = () => listBoards().then(setBoards).catch(e => setErr(e.message));
  useEffect(() => { load(); }, []);

  const submit = async e => {
    e.preventDefault(); setErr("");
    if (!img) { setErr("Choisissez une photo de référence."); return; }
    if (!name.trim()) { setErr("Donnez un nom au modèle de carte."); return; }
    const fd = new FormData();
    fd.append("image", img); fd.append("name", name); fd.append("revision", rev); fd.append("notes", notes); fd.append("board_type", typ);
    if (bom) fd.append("bom", bom);
    setBusy(true);
    try { await addBoard(fd); setImg(null); setPrev(null); setName(""); setRev(""); setNotes(""); setBom(null); setTyp(""); await load(); onChange?.(); }
    catch (er) { setErr(er.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="wrap">
      <div className="page-head">
        <div><h1>Bibliothèque de cartes</h1><p>Une photo nette d'une bonne carte par modèle. Elle sert à reconnaître ce modèle et sa révision, même tourné, réduit ou mal éclairé, puis à redresser la photo avant l'analyse.</p></div>
      </div>
      <div className="boards-layout">
        <form className="panel" onSubmit={submit} aria-labelledby="addh">
          <div className="panel__head"><h2 id="addh">Ajouter une carte de référence</h2></div>
          <div className="panel__body" style={{ paddingTop: 0 }}>
            <div className={`drop${prev ? " has" : ""}`} tabIndex={0} role="button" aria-label="Choisir la photo de référence" onClick={() => imgIn.current.click()}
              onKeyDown={e => (e.key === "Enter" || e.key === " ") && imgIn.current.click()}>
              {prev ? <img src={prev} alt="Aperçu de la photo de référence" /> : <div><UploadCloud aria-hidden="true" /><b>Photo de référence</b>JPG, PNG, TIFF</div>}
              <input ref={imgIn} type="file" accept="image/*" hidden onChange={e => { const f = e.target.files[0]; if (f) { setImg(f); setPrev(URL.createObjectURL(f)); } }} />
            </div>
            <div className="field"><label htmlFor="bn">Nom du modèle</label><input id="bn" className="input" placeholder="ex. Carte alim v2" value={name} onChange={e => setName(e.target.value)} /></div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <div className="field"><label htmlFor="br">Révision</label><input id="br" className="input" placeholder="ex. B" value={rev} onChange={e => setRev(e.target.value)} /></div>
              <div className="field"><label htmlFor="bt">Type</label>
                <select id="bt" className="select" value={typ} onChange={e => setTyp(e.target.value)}><option value="">non précisé</option><option value="bare">nue</option><option value="assembled">assemblée</option></select></div>
            </div>
            <div className="field"><span className="label">BOM (optionnel)</span>
              <div className={`filechip${bom ? " has" : ""}`} role="button" tabIndex={0} onClick={() => bomIn.current.click()} onKeyDown={e => (e.key === "Enter" || e.key === " ") && bomIn.current.click()}>
                <FileSpreadsheet aria-hidden="true" /><span>{bom ? bom.name : "Nomenclature CSV"}</span></div>
              <input ref={bomIn} type="file" accept=".csv,.txt" hidden onChange={e => setBom(e.target.files[0] || null)} />
            </div>
            <div className="field"><label htmlFor="bnote">Notes</label><textarea id="bnote" className="input" rows="2" value={notes} onChange={e => setNotes(e.target.value)} /></div>
            <button className="btn btn--primary go" disabled={busy}><Plus aria-hidden="true" />{busy ? "Ajout…" : "Ajouter à la bibliothèque"}</button>
            {err && <p className="err" role="alert">{err}</p>}
          </div>
        </form>
        <div>
          {boards && boards.length === 0 ? (
            <div className="panel empty"><Layers aria-hidden="true" /><p>Bibliothèque vide.</p><p style={{ maxWidth: "40ch", fontSize: 13.5 }}>Ajoutez une photo de référence par modèle de carte : l'inspection pourra alors reconnaître la carte et la redresser.</p></div>
          ) : (
            <div className="board-grid">
              {(boards || []).map(b => (
                <article className="board-card" key={b.id}>
                  <img src={`/api/boards/${b.id}/image`} alt={`Référence ${b.name}`} loading="lazy" />
                  <div className="meta">
                    <b>{b.name} {b.revision}</b>
                    <span className="muted" style={{ fontSize: 13 }}>carte {boardTypeLabel(b.board_type)}{b.has_bom ? " · BOM" : ""}</span>
                    {b.notes && <span className="muted" style={{ fontSize: 13 }}>{b.notes}</span>}
                    <button className="btn btn--sm btn--ghost" style={{ justifySelf: "start", marginTop: 4, paddingLeft: 0 }} onClick={async () => {
                      if (!confirm(`Supprimer « ${b.name} » de la bibliothèque ?`)) return;
                      await deleteBoard(b.id); load(); onChange?.();
                    }}><Trash2 aria-hidden="true" />Supprimer</button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
