// Thin client for the FastAPI backend (app/server.py). Same endpoints as the previous interface.
export async function api(path, opt) {
  const r = await fetch(path, opt);
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch { /* not JSON */ }
    throw new Error(typeof m === "string" ? m : JSON.stringify(m));
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}

export const getInfo = () => api("/api/info");
export const analyze = fd => api("/api/analyze", { method: "POST", body: fd });
export const getInspection = id => api(`/api/inspections/${id}`);
export const listInspections = (limit = 500) => api(`/api/inspections?limit=${limit}`);
export const deleteInspection = id => api(`/api/inspections/${id}`, { method: "DELETE" });
export const postBom = (id, fd) => api(`/api/inspections/${id}/bom`, { method: "POST", body: fd });
export const ask = (id, question) => api(`/api/inspections/${id}/ask`, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
});
export const getStats = () => api("/api/stats");
export const listBoards = () => api("/api/boards");
export const addBoard = fd => api("/api/boards", { method: "POST", body: fd });
export const deleteBoard = id => api(`/api/boards/${id}`, { method: "DELETE" });

// ---- formatting helpers (French)
export const fmt = (x, d = 2) => (x == null || Number.isNaN(+x)) ? "—"
  : Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
export const pct = (x, d = 1) => x == null ? "—" : `${fmt(100 * x, d)} %`;

export const VERDICT = {
  "CONFORME": { tone: "ok", short: "Conforme" },
  "NON CONFORME": { tone: "crit", short: "Non conforme" },
  "À VÉRIFIER": { tone: "warn", short: "À vérifier" },
};
export const verdictTone = v => VERDICT[v]?.tone || "na";
export const boardTypeLabel = t => t === "bare" ? "nue" : t === "assembled" ? "assemblée" : (t || "—");

// Example files bundled with the interface (public/assets/exemples), all never seen in training.
export const EXAMPLES = [
  { id: "nue", title: "Carte nue", sub: "DeepPCB, groupe de test 12100", img: "/assets/exemples/12100000_test.jpg",
    fields: { board_type: "bare", scale: "1" } },
  { id: "nue2", title: "Carte nue dense", sub: "DeepPCB, groupe de test 90100", img: "/assets/exemples/90100010_test.jpg",
    fields: { board_type: "bare", scale: "1" } },
  { id: "assemblee", title: "Carte assemblée + BOM", sub: "RF100, image de test", img: "/assets/exemples/rf100_test_00002.jpg",
    fields: { board_type: "auto" }, bom: "/assets/exemples/rf100_test_00002_bom_exacte.csv" },
  { id: "gerber", title: "Carte + plan Gerber", sub: "Carte synthétique nouvelle", img: "/assets/exemples/carte_synth_1_simple_photo.jpg",
    fields: { board_type: "bare" }, gerber: "/assets/exemples/carte_synth_1_simple.gbr" },
];

export async function fileFromUrl(url) {
  const r = await fetch(url);
  const b = await r.blob();
  return new File([b], url.split("/").pop(), { type: b.type });
}
