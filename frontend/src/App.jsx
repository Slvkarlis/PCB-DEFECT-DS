import { useCallback, useEffect, useState } from "react";
import { Home as HomeIcon, ScanSearch, History as HistoryIcon, LayoutDashboard, Layers, Boxes, Menu, X, Plus } from "lucide-react";
import { getInfo, getInspection } from "./api.js";
import Home from "./pages/Home.jsx";
import Inspect from "./pages/Inspect.jsx";
import History from "./pages/History.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Boards from "./pages/Boards.jsx";
import Modules, { MODULES } from "./pages/Modules.jsx";

const ROUTES = [
  { id: "accueil", label: "Accueil", icon: HomeIcon },
  { id: "inspection", label: "Inspection", icon: ScanSearch },
  { id: "historique", label: "Historique", icon: HistoryIcon },
  { id: "tableau", label: "Tableau de bord", icon: LayoutDashboard },
  { id: "cartes", label: "Cartes", icon: Layers },
  { id: "modules", label: "Modules", icon: Boxes },
];

// hash routes: #/inspection, #/inspection/<id>, #/historique ...
function parseHash() {
  const [, page = "accueil", id] = location.hash.split("/");
  return { page: ROUTES.some(r => r.id === page) ? page : "accueil", id };
}
export const go = (page, id) => { location.hash = `#/${page}${id ? "/" + id : ""}`; };

export function Mark({ className }) {
  return (
    <svg className={className} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="6" fill="#0f6b47" />
      <circle cx="16" cy="16" r="9" fill="none" stroke="#d39456" strokeWidth="3" />
      <path d="M16 3v6M16 23v6M3 16h6M23 16h6" stroke="#d39456" strokeWidth="2" />
      <circle cx="16" cy="16" r="3" fill="#ffffff" />
    </svg>
  );
}

export default function App() {
  const [route, setRoute] = useState(parseHash());
  const [info, setInfo] = useState(null);
  const [infoErr, setInfoErr] = useState(false);
  const [menu, setMenu] = useState(false);
  const [health, setHealth] = useState(false);
  const [current, setCurrent] = useState(null);

  const refreshInfo = useCallback(() => getInfo().then(i => { setInfo(i); setInfoErr(false); }).catch(() => setInfoErr(true)), []);
  useEffect(() => { refreshInfo(); }, [refreshInfo]);
  useEffect(() => {
    const on = () => { setRoute(parseHash()); setMenu(false); window.scrollTo(0, 0); };
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  // an inspection opened by URL (#/inspection/<id>) is loaded from the history
  useEffect(() => {
    if (route.page === "inspection" && route.id && current?.id !== route.id) {
      getInspection(route.id).then(setCurrent).catch(() => setCurrent(null));
    }
  }, [route, current]);

  const mods = info?.modules || {};
  const avail = MODULES.filter(m => m.key !== "bom").map(m => ({ ...m, on: !!mods[m.key]?.available, why: mods[m.key]?.reason }));

  return (
    <>
      <header className="nav">
        <a className="brand" href="#/accueil" aria-label="PCB Intelligence, accueil"><Mark className="brand__mark" />PCB <b>Intelligence</b></a>
        <nav className={`nav__links${menu ? " open" : ""}`} aria-label="Navigation principale">
          {ROUTES.map(({ id, label, icon: I }) => (
            <a key={id} href={`#/${id}`} aria-current={route.page === id ? "page" : undefined}><I aria-hidden="true" />{label}</a>
          ))}
        </nav>
        <div className="nav__right">
          <button className="health" onClick={() => setHealth(true)} aria-label="État des modules">
            <span className="health__dots">{avail.map(m => <i key={m.key} className={m.on ? "" : "off"} />)}</span>
            <span>{infoErr ? "serveur injoignable" : `${avail.filter(m => m.on).length}/${avail.length} modules`}</span>
          </button>
          <a className="btn btn--primary nav__cta" href="#/inspection" onClick={() => setCurrent(null)}><Plus aria-hidden="true" />Nouvelle inspection</a>
          <button className="btn btn--ghost btn--icon nav__burger" aria-expanded={menu} aria-label={menu ? "Fermer le menu" : "Ouvrir le menu"} onClick={() => setMenu(m => !m)}>
            {menu ? <X /> : <Menu />}
          </button>
        </div>
      </header>

      <main id="main">
        {route.page === "accueil" && <Home info={info} onExample={ex => { setCurrent({ pendingExample: ex }); go("inspection"); }} />}
        {route.page === "inspection" && <Inspect info={info} current={current} setCurrent={setCurrent} />}
        {route.page === "historique" && <History />}
        {route.page === "tableau" && <Dashboard />}
        {route.page === "cartes" && <Boards onChange={refreshInfo} />}
        {route.page === "modules" && <Modules info={info} />}
      </main>

      {health && (
        <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="hh" onClick={e => e.target === e.currentTarget && setHealth(false)}
          onKeyDown={e => e.key === "Escape" && setHealth(false)}>
          <div className="dialog__card">
            <div style={{ display: "flex", alignItems: "center" }}>
              <h2 id="hh">État des modules</h2>
              <button className="btn btn--ghost btn--icon" style={{ marginLeft: "auto" }} onClick={() => setHealth(false)} aria-label="Fermer" autoFocus><X /></button>
            </div>
            {avail.map(m => (
              <div className="health-row" key={m.key}>
                <span className={`badge ${m.on ? "t-ok" : "t-na"}`}>{m.on ? "actif" : "absent"}</span>
                <div><b style={{ fontWeight: 500 }}>{m.title}</b>{!m.on && m.why && <small>{m.why}</small>}</div>
              </div>
            ))}
            <a className="btn" style={{ marginTop: 16 }} href="#/modules" onClick={() => setHealth(false)}>Voir le détail des modules</a>
          </div>
        </div>
      )}
    </>
  );
}
