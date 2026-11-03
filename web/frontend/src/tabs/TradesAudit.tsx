import { useEffect, useState } from "react";
import { Panel, Badge } from "../components/ui";
import { api } from "../api";
import PlanChart from "../components/PlanChart";

/**
 * Trades tab: Dual-mode Diagnostic Workbench
 * - Mode 1: ML Plan Replay (real candidate plans with candlesticks, EMA20, latent return)
 * - Mode 2: RL Episode Replay (PPO transitions with real reward components)
 */
export default function TradesAudit() {
  const [activeMode, setActiveMode] = useState<"ML_PLANS" | "RL_EPISODE">("ML_PLANS");

  // ---- Mode 1: ML Plan Replay State ----
  const [split, setSplit] = useState<"val" | "train">("val");
  const [journal, setJournal] = useState<any>(null);
  const [planWindow, setPlanWindow] = useState<any>(null);
  const [inspect, setInspect] = useState<any>(null);
  const [selRow, setSelRow] = useState<number>(0);
  const [yearFilter, setYearFilter] = useState<string>("ALL");
  const [outcomeFilter, setOutcomeFilter] = useState<string>("ALL");
  const [isChartFullscreen, setIsChartFullscreen] = useState<boolean>(false);
  const [loading, setLoading] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  // ---- Mode 2: RL Episode Replay State ----
  const [rlVariant, setRlVariant] = useState<string>("A");
  const [rlSeed, setRlSeed] = useState<number>(1729);
  const [rlData, setRlData] = useState<any>(null);
  const [rlSelStep, setRlSelStep] = useState<number>(0);
  const [rlLoading, setRlLoading] = useState<boolean>(false);

  // ESC key exits chart fullscreen
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && isChartFullscreen) {
        setIsChartFullscreen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isChartFullscreen]);

  // Load ML Trades Journal
  const loadJournal = () => {
    setLoading("journal");
    const year = yearFilter === "ALL" ? undefined : Number(yearFilter);
    const outcome = outcomeFilter === "ALL" ? undefined : outcomeFilter;
    api
      .quantTradesJournal(split, 100, year, outcome)
      .then((j) => {
        setJournal(j);
        setSelRow(0); // Auto-select row 0 immediately
        setErr(null);
      })
      .catch((e) => setErr(String(e)))
      .finally(() => setLoading(null));
  };

  useEffect(loadJournal, [split, yearFilter, outcomeFilter]); // eslint-disable-line

  const trades = journal?.trades || [];
  const focus = trades[Math.min(selRow, Math.max(trades.length - 1, 0))];

  // Load Candle Window for selected plan
  useEffect(() => {
    if (!focus) return;
    setLoading("window");
    api
      .quantPlanWindow(split, focus.state_index, focus.plan_id)
      .then((w) => {
        setPlanWindow(w);
        setErr(null);
      })
      .catch((e) => setErr(String(e)))
      .finally(() => setLoading(null));
  }, [focus?.state_id, focus?.plan_id, split]);

  // Load Model Inspector for selected plan
  useEffect(() => {
    if (!focus) return;
    let cancelled = false;
    setLoading((l) => (l === null ? "inspect" : l));
    api
      .quantModelInspect(split, focus.state_index, focus.plan_id)
      .then((m) => {
        if (!cancelled) setInspect(m);
      })
      .catch((e) => setErr(String(e)))
      .finally(() => cancelled || setLoading(null));
    return () => {
      cancelled = true;
    };
  }, [focus?.state_id, focus?.plan_id, split]);

  // Load RL Episode transitions
  useEffect(() => {
    if (activeMode !== "RL_EPISODE") return;
    setRlLoading(true);
    api
      .quantRlEpisode(rlVariant, rlSeed, 0, 300)
      .then((data) => {
        setRlData(data);
        setRlSelStep(0);
      })
      .catch((e) => setErr(String(e)))
      .finally(() => setRlLoading(false));
  }, [activeMode, rlVariant, rlSeed]);

  return (
    <div className="space-y-4">
      {/* Top Mode Selector Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-panel border border-edge rounded-lg p-3 text-xs">
        <div className="flex items-center gap-2">
          <span className="text-muted font-semibold">Mode d'analyse :</span>
          <button
            onClick={() => setActiveMode("ML_PLANS")}
            className={`px-3 py-1.5 rounded font-mono font-medium transition-colors ${
              activeMode === "ML_PLANS"
                ? "bg-accent/20 border border-accent text-zinc-100"
                : "border border-edge text-muted hover:text-zinc-300"
            }`}
          >
            Mode 1 · ML Plan Replay
          </button>
          <button
            onClick={() => setActiveMode("RL_EPISODE")}
            className={`px-3 py-1.5 rounded font-mono font-medium transition-colors ${
              activeMode === "RL_EPISODE"
                ? "bg-purple-950/40 border border-purple-500 text-purple-200"
                : "border border-edge text-muted hover:text-zinc-300"
            }`}
          >
            Mode 2 · RL Episode Replay
          </button>
        </div>

        <div className="text-[11px] font-mono text-muted">
          {activeMode === "ML_PLANS" ? (
            <span>
              {loading ? `chargement ${loading}…` : `${trades.length} plans listés sur ${journal?.total_matching_states ?? "—"} états`}
            </span>
          ) : (
            <span>
              {rlLoading ? "chargement RL…" : `${rlData?.count ?? 0} transitions (sur ${rlData?.total_steps ?? "—"} steps)`}
            </span>
          )}
        </div>
      </div>

      {err && (
        <div className="p-3 rounded border border-down bg-down/10 text-down text-xs">
          Erreur API : {err}
        </div>
      )}

      {/* =================================================================== */}
      {/* MODE 1: ML PLAN REPLAY                                              */}
      {/* =================================================================== */}
      {activeMode === "ML_PLANS" && (
        <div className="space-y-4">
          {/* Controls Bar */}
          <div className="flex flex-wrap items-center gap-3 bg-panel border border-edge rounded-lg p-2.5 text-xs">
            <span className="text-muted">Split :</span>
            {(["val", "train"] as const).map((sp) => (
              <button
                key={sp}
                onClick={() => setSplit(sp)}
                className={`px-2.5 py-1 rounded border uppercase font-mono ${
                  split === sp ? "border-accent bg-accent/20 text-zinc-100" : "border-edge text-muted"
                }`}
              >
                {sp}
              </button>
            ))}

            <span className="text-muted ml-2">Année :</span>
            {["ALL", "2022", "2023"].map((y) => (
              <button
                key={y}
                onClick={() => setYearFilter(y)}
                className={`px-2.5 py-1 rounded border font-mono ${
                  yearFilter === y ? "border-accent bg-accent/20 text-zinc-100" : "border-edge text-muted"
                } ${split === "train" && y !== "ALL" ? "opacity-40" : ""}`}
                disabled={split === "train" && y !== "ALL"}
              >
                {y}
              </button>
            ))}

            <span className="text-muted ml-2">Issue :</span>
            {["ALL", "TP_FIRST", "SL_FIRST", "TIMEOUT"].map((o) => (
              <button
                key={o}
                onClick={() => setOutcomeFilter(o)}
                className={`px-2.5 py-1 rounded border font-mono ${
                  outcomeFilter === o ? "border-accent bg-accent/20 text-zinc-100" : "border-edge text-muted"
                }`}
              >
                {o}
              </button>
            ))}

            {focus && (
              <div className="ml-auto font-mono text-info text-[11px]">
                Plan sélectionné : <strong>{focus.plan_id_short}</strong> · Entrée : {focus.entry_ts}
              </div>
            )}
          </div>

          {/* 1. VISUAL WORKBENCH: CHART AT THE TOP (~50% height or Fullscreen) */}
          {focus && planWindow?.candles?.length ? (
            <Panel
              title={`Inspection du plan ${focus.plan_id_short} — Chandeliers 5m réelles, EMA20 ($), Marqueurs & Rendement Latent R`}
              right={
                <div className="flex items-center gap-2">
                  <Badge tone={planWindow.window_complete ? "ok" : "warn"}>
                    {planWindow.window_complete ? "Fenêtre complète" : "Fenêtre incomplète"}
                  </Badge>
                  <button
                    onClick={() => setIsChartFullscreen((v) => !v)}
                    className="px-2 py-0.5 rounded border border-edge bg-panel2 hover:bg-panel text-zinc-200 text-xs font-mono"
                  >
                    {isChartFullscreen ? "✕ Réduire" : "⛶ Plein écran"}
                  </button>
                </div>
              }
            >
              <PlanChart
                candles={planWindow.candles}
                markers={planWindow.markers || []}
                priceLines={planWindow.price_lines || []}
                decisionTime={Math.floor(Date.parse(planWindow.decision_open_ts) / 1000)}
                height={480}
                isFullscreen={isChartFullscreen}
                onToggleFullscreen={() => setIsChartFullscreen((v) => !v)}
              />
              <div className="flex flex-wrap justify-between items-center text-[10px] text-muted mt-2 border-t border-edge/40 pt-1.5 font-mono">
                <div>
                  Bougies postérieures à <code>{planWindow.decision_open_ts}</code> issues de la fenêtre de label (futur).
                </div>
                <div className="flex gap-3">
                  <span className="text-info">■ ENTRY (BUY)</span>
                  <span className="text-amber-400">● PLAN_OPEN (H+n)</span>
                  <span className="text-up">● EXIT TP</span>
                  <span className="text-down">● EXIT SL</span>
                  <span className="text-warn">● EXIT TIMEOUT</span>
                </div>
              </div>
            </Panel>
          ) : (
            focus && (
              <div className="text-xs text-muted py-12 text-center bg-panel border border-edge rounded-lg">
                Chargement de la fenêtre de chandeliers…
              </div>
            )
          )}

          {/* 2. MODEL INSPECTOR PANEL */}
          {inspect?.status === "valid" && (
            <Panel
              title="Model Inspector — ce que le checkpoint a réellement calculé pour cette décision"
              right={
                <Badge tone="info">
                  sha256 {String(inspect.checkpoint_sha256 || "").slice(0, 12)} · T_out={inspect.temperatures?.outcome}
                </Badge>
              }
            >
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                <div>
                  <div className="text-[11px] text-muted mb-1 font-mono">Probabilités (calibrées)</div>
                  <div className="space-y-2 font-mono text-xs">
                    {[
                      ["P(TP first)", inspect.probabilities_calibrated?.p_tp_first, "text-up"],
                      ["P(SL first)", inspect.probabilities_calibrated?.p_sl_first, "text-down"],
                      ["P(timeout)", inspect.probabilities_calibrated?.p_timeout, "text-muted"],
                      ["P(win net>0)", inspect.probabilities_calibrated?.p_win, "text-info"],
                    ].map(([label, v, cls]: any) => (
                      <div key={label}>
                        <div className="flex justify-between">
                          <span className="text-muted">{label}</span>
                          <span className={cls}>{(v * 100).toFixed(2)}%</span>
                        </div>
                        <div className="h-1.5 bg-panel2 rounded overflow-hidden">
                          <div
                            className="h-full"
                            style={{ width: `${(v * 100).toFixed(2)}%`, background: v >= 0.5 ? "#38bdf8" : "#1e3a5f" }}
                          />
                        </div>
                      </div>
                    ))}
                    <div className="flex justify-between pt-1 border-t border-edge">
                      <span className="text-muted">E[R] net prévu</span>
                      <span className={inspect.probabilities_calibrated?.expected_net_return_r > 0 ? "text-up" : "text-down"}>
                        {inspect.probabilities_calibrated?.expected_net_return_r?.toFixed(4)}R
                      </span>
                    </div>
                    <div className="flex justify-between text-[10px] text-muted">
                      <span>Réalisé</span>
                      <span>
                        {inspect.state_plans_ranked?.find?.(
                          (p: any) => p.plan_id === inspect.plan_id
                        )?.realised_outcome ?? focus?.outcome}
                      </span>
                    </div>
                  </div>
                  <div className="text-[11px] text-muted mt-3 mb-1 font-mono">Logits bruts</div>
                  <div className="font-mono text-[11px] text-zinc-300 space-y-0.5">
                    <div>TP {inspect.logits_raw?.tp_first} · SL {inspect.logits_raw?.sl_first} · TO {inspect.logits_raw?.timeout}</div>
                    <div>win logit {inspect.logits_raw?.win} · E[R] logit {inspect.logits_raw?.net_return_r}</div>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-muted mb-1 font-mono">
                    Influence par groupe de features (part L1)
                  </div>
                  <div className="space-y-2 font-mono text-xs">
                    {Object.entries(inspect.group_attribution_share || {})
                      .sort((a, b) => (b[1] as number) - (a[1] as number))
                      .map(([g, s]: any) => (
                        <div key={g}>
                          <div className="flex justify-between">
                            <span className="text-muted">{g}</span>
                            <span className="text-zinc-100">{(s * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 bg-panel2 rounded overflow-hidden">
                            <div className="h-full bg-accent" style={{ width: `${s * 100}%` }} />
                          </div>
                        </div>
                      ))}
                  </div>
                  <div className="text-[10px] text-muted mt-2 font-mono">
                    FiLM actifs : 4h→1h γ {inspect.film_activations?.gamma_4h_to_1h_mean_abs} / 1h→5m γ{" "}
                    {inspect.film_activations?.gamma_1h_to_5m_mean_abs}
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-muted mb-1 font-mono">Top features de la décision</div>
                  <div className="max-h-[170px] overflow-y-auto">
                    <table className="w-full text-[10px] font-mono">
                      <tbody>
                        {(inspect.top_features || []).map((f: any, i: number) => (
                          <tr key={i} className="border-b border-edge/30">
                            <td className="py-0.5 text-muted break-all">
                              {f.feature}
                              <span className="text-[9px] text-muted/60"> ({f.group})</span>
                            </td>
                            <td className={`py-0.5 text-right ${f.attribution > 0 ? "text-up" : "text-down"}`}>
                              {f.attribution > 0 ? "+" : ""}{f.attribution}
                            </td>
                            <td className="py-0.5 text-right text-muted">{f.raw_value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </Panel>
          )}

          {/* 3. JOURNAL TABLE BELOW */}
          {journal && (
            <Panel
              title="Journal des plans retenus (TP=1.5R par état — sélection auto du premier plan)"
              right={<Badge tone="info">{journal.source ? "source : plans.parquet" : ""}</Badge>}
            >
              <div className="overflow-x-auto max-h-[380px]">
                <table className="w-full text-[11px] font-mono">
                  <thead className="text-muted text-left sticky top-0 bg-panel border-b border-edge">
                    <tr>
                      <th className="py-1.5 pr-2">#</th>
                      <th className="py-1.5 pr-2">État / Plan</th>
                      <th className="py-1.5 pr-2">Entrée (UTC)</th>
                      <th className="py-1.5 pr-2 text-right">Entrée $</th>
                      <th className="py-1.5 pr-2 text-right">SL $</th>
                      <th className="py-1.5 pr-2 text-right">TP $</th>
                      <th className="py-1.5 pr-2 text-right">Sortie $</th>
                      <th className="py-1.5 pr-2">Issue</th>
                      <th className="py-1.5 pr-2 text-right">Net R 0.5%</th>
                      <th className="py-1.5 pr-2 text-right">MFE / MAE %</th>
                      <th className="py-1.5 pr-2 text-right">Horizon</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trades.map((t: any, i: number) => (
                      <tr
                        key={t.plan_id + t.state_id}
                        onClick={() => setSelRow(i)}
                        className={`border-t border-edge/40 cursor-pointer ${
                          selRow === i ? "bg-accent/20 text-zinc-100 font-semibold" : "hover:bg-panel2"
                        }`}
                      >
                        <td className="py-1 pr-2 text-muted">{i}</td>
                        <td className="py-1 pr-2 text-info">{t.plan_id_short}</td>
                        <td className="py-1 pr-2 text-muted">{t.entry_ts}</td>
                        <td className="py-1 pr-2 text-right">${t.entry_price?.toFixed(2)}</td>
                        <td className="py-1 pr-2 text-right text-down">${t.stop_price?.toFixed(2)}</td>
                        <td className="py-1 pr-2 text-right text-up">${t.target_price?.toFixed(2)}</td>
                        <td className="py-1 pr-2 text-right">${t.exit_price?.toFixed(2)}</td>
                        <td className="py-1 pr-2">
                          <Badge tone={t.outcome === "TP_FIRST" ? "ok" : t.outcome === "SL_FIRST" ? "crit" : "default"}>
                            {t.outcome}
                          </Badge>
                        </td>
                        <td className={`py-1 pr-2 text-right ${t.net_return_r_05 > 0 ? "text-up" : "text-down"}`}>
                          {t.net_return_r_05 >= 0 ? "+" : ""}{t.net_return_r_05?.toFixed(3)}R
                        </td>
                        <td className="py-1 pr-2 text-right text-muted">
                          {(t.mfe_pct * 100).toFixed(2)} / {(t.mae_pct * 100).toFixed(2)}
                        </td>
                        <td className="py-1 pr-2 text-right text-muted">{t.horizon_bars}b</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
        </div>
      )}

      {/* =================================================================== */}
      {/* MODE 2: RL EPISODE REPLAY                                           */}
      {/* =================================================================== */}
      {activeMode === "RL_EPISODE" && (
        <div className="space-y-4">
          {/* Controls Bar for RL */}
          <div className="flex flex-wrap items-center gap-3 bg-panel border border-edge rounded-lg p-2.5 text-xs">
            <span className="text-muted">Arm / Variant :</span>
            {["A", "B", "C"].map((arm) => (
              <button
                key={arm}
                onClick={() => setRlVariant(arm)}
                className={`px-3 py-1 rounded border font-mono ${
                  rlVariant === arm ? "border-purple-500 bg-purple-950/40 text-purple-200" : "border-edge text-muted"
                }`}
              >
                Arm {arm}
              </button>
            ))}

            <span className="text-muted ml-3">Seed :</span>
            {[1729, 1730, 1731].map((s) => (
              <button
                key={s}
                onClick={() => setRlSeed(s)}
                className={`px-3 py-1 rounded border font-mono ${
                  rlSeed === s ? "border-purple-500 bg-purple-950/40 text-purple-200" : "border-edge text-muted"
                }`}
              >
                {s}
              </button>
            ))}

            <div className="ml-auto font-mono text-[11px] text-zinc-400">
              Source : <code>{rlData?.source ?? "chargement..."}</code>
            </div>
          </div>

          {/* Explicit Honesty Banner */}
          <div className="p-3 rounded-lg border border-purple-500/30 bg-purple-950/20 text-xs font-mono text-purple-200 flex items-start gap-2">
            <span className="text-base">ℹ</span>
            <div>
              <strong>Replay des transitions PPO d'entraînement :</strong> Visualisation séquentielle par step.
              Chaque récompense est décomposée selon les fonctions de pénalité de l'environnement réel.
              Les transitions historiques ne comportent pas de timestamp marché (instrumentation appliquée pour les prochains runs).
            </div>
          </div>

          {/* RL Transition Summary Cards */}
          {rlData?.transitions?.length ? (
            <>
              {(() => {
                const tr = rlData.transitions[Math.min(rlSelStep, rlData.transitions.length - 1)];
                const rc = tr?.reward_components || {};
                return (
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs font-mono">
                    <div className="p-3 bg-panel border border-edge rounded-lg">
                      <div className="text-muted text-[10px]">Step courant</div>
                      <div className="text-lg text-info font-semibold">{tr.step}</div>
                      <div className="text-muted text-[10px]">Position: {tr.positions_open} ouverte(s)</div>
                    </div>
                    <div className="p-3 bg-panel border border-edge rounded-lg">
                      <div className="text-muted text-[10px]">Reward global</div>
                      <div className={`text-lg font-semibold ${tr.reward >= 0 ? "text-up" : "text-down"}`}>
                        {tr.reward?.toFixed(5)}
                      </div>
                      <div className="text-muted text-[10px]">Critic: {tr.critic_value?.toFixed(4) ?? "—"}</div>
                    </div>
                    <div className="p-3 bg-panel border border-edge rounded-lg">
                      <div className="text-muted text-[10px]">Solde Cash</div>
                      <div className="text-lg text-zinc-100 font-semibold">${tr.cash_observed?.toFixed(2)}</div>
                      <div className="text-muted text-[10px]">Exposition: ${tr.exposure_observed?.toFixed(2)}</div>
                    </div>
                    <div className="p-3 bg-panel border border-edge rounded-lg">
                      <div className="text-muted text-[10px]">PnL Reward</div>
                      <div className={`text-lg font-semibold ${(rc.pnl_reward || 0) >= 0 ? "text-up" : "text-down"}`}>
                        {(rc.pnl_reward || 0).toFixed(4)}
                      </div>
                      <div className="text-muted text-[10px]">Drawdown: {(rc.drawdown_pct || 0).toFixed(2)}%</div>
                    </div>
                    <div className="p-3 bg-panel border border-edge rounded-lg">
                      <div className="text-muted text-[10px]">Pénalités comportementales</div>
                      <div className="text-lg text-down font-semibold">
                        {(rc.behavior_penalty || 0).toFixed(4)}
                      </div>
                      <div className="text-muted text-[10px]">Symmetry: {(rc.symmetry_penalty || 0).toFixed(4)}</div>
                    </div>
                  </div>
                );
              })()}

              {/* Reward Progression Graph by Step */}
              <Panel title="Trajectoire du Reward & Critic Value par Step d'entraînement">
                <div className="space-y-2">
                  <div className="h-40 flex items-end gap-1 bg-panel2/50 border border-edge rounded p-2 overflow-x-auto">
                    {rlData.transitions.map((t: any, i: number) => {
                      const clampedR = Math.max(-0.5, Math.min(0.5, t.reward || 0));
                      const heightPct = Math.min(100, Math.max(10, Math.abs(clampedR) * 180));
                      const isSel = i === rlSelStep;
                      return (
                        <div
                          key={t.step}
                          onClick={() => setRlSelStep(i)}
                          className={`flex-1 min-w-[6px] max-w-[12px] cursor-pointer rounded-t transition-all ${
                            isSel ? "ring-2 ring-accent" : "hover:opacity-80"
                          } ${t.reward >= 0 ? "bg-up" : "bg-down"}`}
                          style={{ height: `${heightPct}%` }}
                          title={`Step ${t.step} | Reward: ${t.reward?.toFixed(4)} | Positions: ${t.positions_open}`}
                        />
                      );
                    })}
                  </div>
                  <div className="text-[10px] text-muted font-mono flex justify-between">
                    <span>Step initial : {rlData.transitions[0]?.step}</span>
                    <span>Cliquez sur une barre pour inspecter le step</span>
                    <span>Step final : {rlData.transitions[rlData.transitions.length - 1]?.step}</span>
                  </div>
                </div>
              </Panel>

              {/* Detailed Breakdown of Selected Step */}
              {(() => {
                const tr = rlData.transitions[Math.min(rlSelStep, rlData.transitions.length - 1)];
                const rc = tr?.reward_components || {};
                return (
                  <Panel title={`Détail des composantes de récompense — Step ${tr.step}`}>
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 font-mono text-xs">
                      <div>
                        <div className="text-muted text-[11px] mb-2 font-semibold">Vecteur d'action proposé :</div>
                        <div className="space-y-1">
                          {(tr.proposed_action_vector || []).map((v: number, idx: number) => (
                            <div key={idx} className="flex justify-between p-1 bg-panel2 rounded">
                              <span className="text-muted">A[{idx}]</span>
                              <span className={v >= 0 ? "text-up" : "text-down"}>{v.toFixed(4)}</span>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div>
                        <div className="text-muted text-[11px] mb-2 font-semibold">Composantes positives & bonus :</div>
                        <div className="space-y-1">
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">pnl_reward</span>
                            <span className="text-up">{(rc.pnl_reward || 0).toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">closure_bonus</span>
                            <span className="text-up">{(rc.closure_bonus || 0).toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">survival_bonus</span>
                            <span className="text-up">{(rc.survival_bonus || 0).toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">capacity_reward</span>
                            <span className="text-up">{(rc.capacity_reward || 0).toFixed(4)}</span>
                          </div>
                        </div>
                      </div>

                      <div>
                        <div className="text-muted text-[11px] mb-2 font-semibold">Pénalités appliquées :</div>
                        <div className="space-y-1">
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">behavior_penalty</span>
                            <span className="text-down">{(rc.behavior_penalty || 0).toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">drawdown_penalty</span>
                            <span className="text-down">{(rc.drawdown_penalty || 0).toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">symmetry_penalty</span>
                            <span className="text-down">{(rc.symmetry_penalty || 0).toFixed(4)}</span>
                          </div>
                          <div className="flex justify-between p-1 bg-panel2 rounded">
                            <span className="text-muted">inaction_penalty</span>
                            <span className="text-down">{(rc.inaction_penalty || 0).toFixed(4)}</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </Panel>
                );
              })()}
            </>
          ) : (
            <div className="py-12 text-center text-xs text-muted bg-panel border border-edge rounded-lg">
              Aucune transition chargée.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
