import { useState } from "react";
import TradeViz from "./tabs/TradeViz";
import Reliability from "./tabs/Reliability";
import Soon from "./tabs/Soon";
import { usePoll } from "./usePoll";
import { api } from "./api";
import { TraceProvider } from "./TraceContext";
import DecisionGraph from "./tabs/DecisionGraph";
import EventStream from "./tabs/EventStream";
import FinancialFlow from "./tabs/FinancialFlow";
import QuantResearchCockpit from "./tabs/QuantResearchCockpit";
import TradesAudit from "./tabs/TradesAudit";

// Three-block cockpit (Research / Trade audit / Execution-left-aside).
// Zombie PPO tabs (Dashboard, Training, Metrics, Models, Hyper Lab, Backtest,
// Paper, Live) are removed from the navigation; their sources stay on disk and
// are simply not routed. Execution (Paper/Live/Settings) remains showable for
// transparency but is explicitly read-only "not available".
const BLOCKS: { label: string; tabs: string[] }[] = [
  { label: "Recherche & Métriques", tabs: ["Quant Research", "Validator"] },
  { label: "Audit Trade & Plan", tabs: ["Trades", "Decision Graph", "Event Stream", "Financial Flow"] },
  { label: "Exécution (désactivée)", tabs: ["Paper", "Settings"] },
];
const TABS = BLOCKS.flatMap((b) => b.tabs) as string[];
type Tab = (typeof TABS)[number];

export default function App() {
  const [tab, setTab] = useState<string>("Quant Research");
  const { data: health } = usePoll(api.health, 8000);
  const { data: collapse } = usePoll(api.collapse, 6000);
  const apiOk = health?.status === "ok";
  const danger = collapse?.level === "critical";

  return (
    <TraceProvider navigate={view=>setTab(view)}><div className="min-h-screen flex flex-col">
      <header className="border-b border-edge bg-panel/80 backdrop-blur sticky top-0 z-20">
        <div className="px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-accent text-lg">◢◤</span>
            <h1 className="text-sm font-semibold tracking-widest">
              ADAN <span className="text-info">MISSION</span>{" "}
              <span className="text-muted">CONTROL</span>
            </h1>
            <span className="text-[10px] text-muted hidden sm:inline">
              BTC/USDT · SPOT · scalper · lev 1
            </span>
          </div>
          <div className="flex items-center gap-3">
            {danger && (
              <span className="text-[11px] text-down border border-down/40 bg-down/10 rounded-full px-2 py-0.5 animate-pulse">
                ⚠ COLLAPSE
              </span>
            )}
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="text-[11px] text-info hover:underline"
            >
              API ↗
            </a>
            <span
              className={`flex items-center gap-1 text-[11px] ${
                apiOk ? "text-up" : "text-down"
              }`}
            >
              <span className={apiOk ? "pulse-dot" : ""}>●</span>
              {apiOk ? "API OK" : "API HORS LIGNE"}
            </span>
          </div>
        </div>
        <nav className="px-2 flex gap-1 overflow-x-auto items-center">
          {BLOCKS.map((b, bi) => (
            <span key={b.label} className="flex items-center">
              {bi > 0 && <span className="mx-2 text-edge select-none">|</span>}
              {b.tabs.map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  className={`px-3 py-2 text-xs whitespace-nowrap border-b-2 transition-colors ${
                    tab === t
                      ? "border-accent text-zinc-100"
                      : "border-transparent text-muted hover:text-zinc-300"
                  }`}
                >
                  {t}
                </button>
              ))}
            </span>
          ))}
        </nav>
      </header>

      <main className="flex-1 p-4 max-w-[1500px] w-full mx-auto">
        {tab === "Quant Research" && <QuantResearchCockpit />}
        {tab === "Validator" && <Reliability />}
        {tab === "Trades" && <TradesAudit />}
        {tab === "Decision Graph" && <DecisionGraph />}
        {tab === "Event Stream" && <EventStream />}
        {tab === "Financial Flow" && <FinancialFlow />}
        {tab === "TradeViz-légacy" && <TradeViz />}
        {(tab === "Paper" || tab === "Settings") && (
          <Soon
            name={tab === "Paper" ? "Paper Trading" : "Settings"}
            phase="Hors périmètre"
            desc={
              tab === "Paper"
                ? "Aucun trade exécuté : le modèle actuel (System-One plans) est en phase de recherche. Les candidats sont audités dans l'onglet Trades."
                : "Les FRAIS (0.5%) sont verrouillés et non éditables. Notifications non connectées."
            }
          />
        )}
      </main>

      <footer className="border-t border-edge px-4 py-2 text-[10px] text-muted flex justify-between">
        <span>ADAN0 v2 — Cockpit de recherche & audit (plans TP/SL/TIMEOUT exogènes)</span>
        <span>frais scénarios 0.5% / 0.2% · fee_verified=false · TEST scellé non lu</span>
      </footer>
    </div></TraceProvider>
  );
}
