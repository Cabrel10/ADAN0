import { useEffect, useState } from "react";
import { Panel, Badge } from "../components/ui";
import { api } from "../api";
import PlanChart from "../components/PlanChart";

/**
 * Trades tab: audit of real candidate plans (TP=1.5R selection, VAL rows).
 * Every number comes from the parquet plan dataset + observability artifacts;
 * the Model Inspector panel runs a live forward pass on the checkpoint.
 */
export default function TradesAudit() {
  const [split, setSplit] = useState<"val" | "train">("val");
  const [journal, setJournal] = useState<any>(null);
  const [planWindow, setPlanWindow] = useState<any>(null);
  const [inspect, setInspect] = useState<any>(null);
  const [selRow, setSelRow] = useState<number>(0);
  const [yearFilter, setYearFilter] = useState<string>("ALL");
  const [outcomeFilter, setOutcomeFilter] = useState<string>("ALL");
  const [loading, setLoading] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadJournal = () => {
    setLoading("journal");
    const year = yearFilter === "ALL" ? undefined : Number(yearFilter);
    const outcome = outcomeFilter === "ALL" ? undefined : outcomeFilter;
    api
      .quantTradesJournal(split, 100, year, outcome)
      .then((j) => {
        setJournal(j);
        setSelRow(0);
        setErr(null);
      })
      .catch((e) => setErr(String(e)))
      .finally(() => setLoading(null));
  };

  useEffect(loadJournal, [split, yearFilter, outcomeFilter]); // eslint-disable-line

  const trades = journal?.trades || [];
  const focus = trades[Math.min(selRow, Math.max(trades.length - 1, 0))];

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
    // eslint-disable-next-line
  }, [focus?.state_id, focus?.plan_id, split]);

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
    // eslint-disable-next-line
  }, [focus?.state_id, focus?.plan_id, split]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3 bg-panel border border-edge rounded-lg p-3 text-xs">
        <span className="text-muted">Split :</span>
        {(["val", "train"] as const).map((sp) => (
          <button
            key={sp}
            onClick={() => setSplit(sp)}
            className={`px-3 py-1 rounded border uppercase font-mono ${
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
            className={`px-3 py-1 rounded border font-mono ${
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
            className={`px-3 py-1 rounded border font-mono ${
              outcomeFilter === o ? "border-accent bg-accent/20 text-zinc-100" : "border-edge text-muted"
            }`}
          >
            {o}
          </button>
        ))}
        <span className="ml-auto text-muted font-mono">
          {loading ? `chargement ${loading}…` : `${trades.length} plans listés sur ${journal?.total_matching_states ?? "—"} états`}
        </span>
      </div>

      {err && (
        <div className="p-3 rounded border border-down bg-down/10 text-down text-xs">
          Erreur API : {err}
        </div>
      )}

      {journal && (
        <Panel
          title="Journal des plans retenus (TP=1.5R par état — plans candidats, PAS des ordres exécutés)"
          right={<Badge tone="info">{journal.source ? "source : plans.parquet + selection artifacts" : ""}</Badge>}
        >
          <div className="overflow-x-auto max-h-[420px]">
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
                  <th className="py-1.5 pr-2 text-right">Net R 0.2%</th>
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
                      selRow === i ? "bg-accent/10 text-zinc-100" : "hover:bg-panel2"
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
                      {t.net_return_r_02 >= 0 ? "+" : ""}{t.net_return_r_02?.toFixed(3)}R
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
          <div className="text-[10px] text-muted mt-2">
            Ces lignes sont des plans candidats du dataset (entry = prochaine ouverture 5m, SL/TP fixes, horizon
            borné). Elles ne constituent pas des ordres envoyés sur un exchange et leurs R nets utilisent les
            scénarios de frais 0.5% / 0.2% (fee_verified = false).
          </div>
        </Panel>
      )}

      {focus && planWindow?.candles?.length ? (
        <Panel
          title={`Inspection du plan ${focus.plan_id_short} — bougies 5m réelles, entrée/sortie/SL/TP/MFE/MAE`}
          className="lg:col-span-2"
          right={
            planWindow.window_complete ? <Badge tone="ok">Fenêtre complète</Badge> : <Badge tone="warn">Fenêtre incomplète</Badge>
          }
        >
          <PlanChart
            candles={planWindow.candles}
            markers={planWindow.markers || []}
            priceLines={planWindow.price_lines || []}
            decisionTime={Math.floor(Date.parse(planWindow.decision_open_ts) / 1000)}
            height={430}
          />
          <div className="text-[10px] text-muted mt-2">
            Les bougies postérieures à <code>{planWindow.decision_open_ts}</code> appartiennent à la fenêtre de
            label (futur) et ne sont visibles qu'à la rétrospective.
          </div>
        </Panel>
      ) : (
        focus && <div className="text-xs text-muted py-8">Chargement de la fenêtre de bougies…</div>
      )}

      {inspect?.status === "valid" && (
        <Panel
          title="Model Inspector — ce que le checkpoint a réellement calculé pour cette décision"
          right={
            <Badge tone="info">
              sha256 {String(inspect.checkpoint_sha256 || "").slice(0, 12)} · T_out={" "}
              {inspect.temperatures?.outcome}
            </Badge>
          }
        >
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div>
              <div className="text-[11px] text-muted mb-1">Probabilités (calibrées)</div>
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
                    )?.realised_outcome ?? focus.outcome}
                  </span>
                </div>
              </div>
              <div className="text-[11px] text-muted mt-3 mb-1">Logits bruts</div>
              <div className="font-mono text-[11px] text-zinc-300 space-y-0.5">
                <div>TP {inspect.logits_raw?.tp_first} · SL {inspect.logits_raw?.sl_first} · TO {inspect.logits_raw?.timeout}</div>
                <div>win logit {inspect.logits_raw?.win} · E[R] logit {inspect.logits_raw?.net_return_r}</div>
              </div>
            </div>

            <div>
              <div className="text-[11px] text-muted mb-1">
                Influence par groupe de features (part L1, gradient×input)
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
              <div className="text-[10px] text-muted mt-2">
                FiLM actifs (normes moy. abs.) : 4h→1h γ{" "}
                {inspect.film_activations?.gamma_4h_to_1h_mean_abs} / 1h→5m γ{" "}
                {inspect.film_activations?.gamma_1h_to_5m_mean_abs} / plan γ{" "}
                {inspect.film_activations?.gamma_plan_mean_abs}
              </div>
            </div>

            <div>
              <div className="text-[11px] text-muted mb-1">Top 12 features de la décision</div>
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
              <div className="text-[10px] text-muted mt-2">
                Attribution = gradient du score (E[R] + logit_TP − logit_SL) × valeur d'entrée normalisée.
                Positive : pousse vers la sortie (acheter) ; négative : freine.
              </div>
            </div>
          </div>
        </Panel>
      )}
    </div>
  );
}
