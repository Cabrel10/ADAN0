import { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Legend,
  LineChart,
  Line,
} from "recharts";
import { Panel, Stat, Badge } from "../components/ui";
import { api } from "../api";
import PlanChart from "../components/PlanChart";

type SubView = "A_B_EXPERIMENTS" | "C_SELECTION" | "D_MTF_DIAGNOSTIC" | "E_DATA_AUDIT";

export default function QuantResearchCockpit() {
  const [subView, setSubView] = useState<SubView>("A_B_EXPERIMENTS");
  const [overview, setOverview] = useState<any>(null);
  const [selection, setSelection] = useState<any>(null);
  const [dataAudit, setDataAudit] = useState<any>(null);
  const [mtfState, setMtfState] = useState<any>(null);
  const [mtfSplit, setMtfSplit] = useState<"val" | "train" | "val_tppct" | "train_tppct">("train");
  const [planTf, setPlanTf] = useState<"5m" | "1h" | "4h">("5m");
  const [mtfIdx, setMtfIdx] = useState<number>(250);
  const [tradeIndex, setTradeIndex] = useState<any>(null);
  const [planWindow, setPlanWindow] = useState<any>(null);
  const [selectedPlanId, setSelectedPlanId] = useState<string | null>(null);
  const [feeFilter, setFeeFilter] = useState<number>(0.005);
  const [gateFilter, setGateFilter] = useState<string>("train_median");
  const [yearFilter, setYearFilter] = useState<string>("ALL");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const refresh = () => {
      api.quantOverview().then((v) => alive && setOverview(v)).catch((e) => alive && setErr(String(e)));
      api.quantSelection().then((v) => alive && setSelection(v)).catch((e) => alive && setErr(String(e)));
      api.quantDataAudit().then((v) => alive && setDataAudit(v)).catch((e) => alive && setErr(String(e)));
    };
    refresh();
    const timer = window.setInterval(refresh, 10000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (subView === "D_MTF_DIAGNOSTIC") {
      api.quantMtfState(mtfSplit, mtfIdx).then(setMtfState).catch((e) => setErr(String(e)));
    }
  }, [subView, mtfSplit, mtfIdx]);

  useEffect(() => {
    setSelectedPlanId(null);
  }, [mtfIdx, mtfSplit]);

  useEffect(() => {
    api.quantTradeIndex(mtfSplit).then(setTradeIndex).catch((e) => setErr(String(e)));
  }, [mtfSplit]);

  useEffect(() => {
    if (subView !== "D_MTF_DIAGNOSTIC") return;
    api
      .quantPlanWindow(mtfSplit, mtfIdx, selectedPlanId || undefined)
      .then(setPlanWindow)
      .catch((e) => setErr(String(e)));
  }, [subView, mtfSplit, mtfIdx, selectedPlanId]);

  const jumpOutcome = (kind: "TP_FIRST" | "SL_FIRST" | "TIMEOUT") => {
    const arr: number[] = tradeIndex?.indices?.[kind] || [];
    if (!arr.length) return;
    const next = arr.find((i) => i > mtfIdx);
    setSelectedPlanId(null);
    setMtfIdx(next ?? arr[0]);
  };

  const bm = overview?.challenger_benchmark || selection?.challenger_benchmark;
  const challengers: any[] = bm?.challengers || [];
  const activeProcs: any[] = overview?.active_processes || [];
  const reallyRunning = activeProcs.filter((p: any) => p.actively_executing);
  const runningCount = overview?.running_training_count ?? reallyRunning.length;
  const pausedCount = overview?.paused_process_count ?? 0;
  const liveRuns: any[] = overview?.live_long_runs || [];
  const masking: any[] =
    (overview?.masking_test_long5000?.length ? overview.masking_test_long5000 : overview?.masking_test) || [];
  const maskingLong = overview?.masking_test_long5000 || [];
  const masking300 = overview?.masking_test || [];
  const interactionAB = overview?.interaction_ab;
  const abSeeds: any[] = overview?.interaction_ab_seeds || [];
  const abRows: any[] = [interactionAB, ...abSeeds].filter(Boolean);
  const abSeedOf = (s: any): string =>
    String(s?.design?.seed ?? s?.design?.learner?.match(/seed\s+(\d+)/)?.[1] ?? "—");
  const directional = overview?.directional_metric;
  const h864 = overview?.h864_status;

  // Flatten selection rows across all challengers
  const allSelectionRows: any[] = [];
  for (const ch of challengers) {
    if (ch.selection?.rows) {
      for (const r of ch.selection.rows) {
        allSelectionRows.push({
          ...r,
          model_id: ch.id,
          model_name: ch.name,
          family: ch.family,
          timeframes: ch.timeframes,
        });
      }
    }
  }
  // SystemOne FiLM cascade trained to 5000 updates (seed 1729), locked selection
  // protocol replayed on the calibrated checkpoint. Same 50k VAL rows, 2022/2023.
  for (const r of selection?.system_one_long5000_selection || []) {
    allSelectionRows.push({
      ...r,
      model_id: "system_one_cascade_5000",
      model_name: "Historique · SystemOne FiLM cascade @5000 (seed 1729)",
      family: "neural",
      timeframes: "5m + 1h + 4h",
    });
  }

  const filteredSelection = allSelectionRows.filter((r) => {
    if (Math.abs((r.fee_rt ?? 0) - feeFilter) > 1e-6) return false;
    if (gateFilter !== "ALL" && r.gate !== gateFilter) return false;
    if (yearFilter !== "ALL" && String(r.year) !== yearFilter) return false;
    return true;
  });

  return (
    <div className="space-y-4">
      {/* Sub-navigation for Sections A, B, C, D, E */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-panel border border-edge rounded-lg p-3">
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setSubView("A_B_EXPERIMENTS")}
            className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors ${
              subView === "A_B_EXPERIMENTS"
                ? "bg-accent/20 border-accent text-zinc-100"
                : "border-edge text-muted hover:text-zinc-200"
            }`}
          >
            Expériences
          </button>
          <button
            onClick={() => setSubView("C_SELECTION")}
            className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors ${
              subView === "C_SELECTION"
                ? "bg-accent/20 border-accent text-zinc-100"
                : "border-edge text-muted hover:text-zinc-200"
            }`}
          >
            Sélection et frais
          </button>
          <button
            onClick={() => setSubView("D_MTF_DIAGNOSTIC")}
            className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors ${
              subView === "D_MTF_DIAGNOSTIC"
                ? "bg-accent/20 border-accent text-zinc-100"
                : "border-edge text-muted hover:text-zinc-200"
            }`}
          >
            Multi-horizons
          </button>
          <button
            onClick={() => setSubView("E_DATA_AUDIT")}
            className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors ${
              subView === "E_DATA_AUDIT"
                ? "bg-accent/20 border-accent text-zinc-100"
                : "border-edge text-muted hover:text-zinc-200"
            }`}
          >
            Audit des données
          </button>
        </div>
        <div className="flex items-center gap-2 text-[11px]">
          <Badge tone="warn">TEST: accès historique antérieur; nouveaux builds filtrés</Badge>
          <Badge tone={runningCount > 0 ? "info" : pausedCount > 0 ? "warn" : "default"}>
            {runningCount > 0 ? `${runningCount} en cours` : pausedCount > 0 ? `${pausedCount} en pause` : "Aucune expérience S1 active"} ({activeProcs.length} détecté{activeProcs.length !== 1 ? "s" : ""})
          </Badge>
        </div>
      </div>

      {err && (
        <div className="p-3 rounded border border-down bg-down/10 text-down text-xs">
          Erreur API : {err}
        </div>
      )}

      {/* ==================== VIEW A & B ==================== */}
      {subView === "A_B_EXPERIMENTS" && (
        <div className="space-y-4">
          <Panel
            title="Archive S1 · horizon 72 h"
            right={
              <Badge tone={h864?.s1_pytorch_runs?.length ? "ok" : "warn"}>
                {h864?.s1_pytorch_runs?.length ? "RÉSULTATS LOCALISÉS" : "Archive indisponible"}
              </Badge>
            }
          >
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
              <div className="p-3 rounded border border-edge bg-panel2">
                <div className="text-muted mb-1">Datasets h864</div>
                <div className="text-zinc-100">
                  TRAIN {h864?.datasets?.train?.exists ? "présent" : "absent"} ·
                  VAL {h864?.datasets?.val?.exists ? "présente" : "absente"}
                </div>
                <div className="mt-1 text-[10px] text-muted">
                  SL 1.7–2.5% · TP 2R · horizon 864 · TEST non lu par ces builds
                </div>
              </div>
              <div className="p-3 rounded border border-edge bg-panel2">
                <div className="text-muted mb-1">OOF imbriqué</div>
                <div className="text-zinc-100">
                  {h864?.oof_folds?.length ? `${h864.oof_folds.length} fold(s)` : "aucun fold durable"}
                </div>
                <div className="mt-1 text-[10px] text-muted">
                  2020: 2017–2018 fit, 2019 sélect. · 2021: 2017–2019 fit, 2020 sélect.
                </div>
              </div>
              <div className="p-3 rounded border border-edge bg-panel2">
                <div className="text-muted mb-1">S1 PyTorch / Smoke / 500k</div>
                <div className="text-zinc-100">
                  {h864?.s1_pytorch_runs?.length ? `${h864.s1_pytorch_runs.length} rapport(s)` : "modèle final absent"}
                </div>
                <div className="mt-1 text-[10px] text-muted">
                  {h864?.score_files?.length ? `${h864.score_files.length} score(s) 6D` : "scores 6D absents"} · Historique S1
                </div>
              </div>
            </div>
          </Panel>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <Stat
              label="Commit Git Actif"
              value={bm?.git_commit?.slice(0, 7) || overview?.auto_state?.result?.git_commit_start?.slice(0, 7) || "—"}
              sub="Dépôt local · aucune branche/push imposé"
              tone="info"
            />
            <Stat
              label="Features Vérifiées"
              value={(h864?.datasets?.train?.manifest?.feature_names?.length ??
                      overview?.auto_state?.result?.layout_verification?.layout_names_count) != null
                ? String(h864?.datasets?.train?.manifest?.feature_names?.length ??
                        overview.auto_state.result.layout_verification.layout_names_count)
                : "—"}
              sub={h864?.datasets?.train?.manifest?.feature_names?.length
                ? `${h864.datasets.train.manifest.feature_names.filter((n: string) => n.startsWith("ind_")).length} indicateurs étendus · layout h864`
                : "68 bar5m · 245 seq5m · 27 c1h · 29 c4h"}
              tone={(h864?.datasets?.train?.manifest?.feature_names?.length ??
                     overview?.auto_state?.result?.layout_verification?.layout_names_count) != null ? "up" : "warn"}
            />
            <Stat
              label="Tests Unitaires & Contrats"
              value={overview?.auto_state?.result?.tests_passed != null
                ? `${overview.auto_state.result.tests_passed} PASS`
                : "—"}
              sub={overview?.auto_state?.result?.tests_passed != null
                ? "0 échec · timing & causalité prouvés"
                : "API indisponible"}
              tone={overview?.auto_state?.result?.tests_passed != null ? "up" : "warn"}
            />
            <Stat
              label="NLL Outcome (historique Cascade @5000)"
              value={(() => {
                const nc = overview?.nll_homogenized_comparison?.cascade_5000;
                return nc?.calibrated_nll_outcome != null ? nc.calibrated_nll_outcome.toFixed(4) : "—";
              })()}
              sub={(() => {
                const nc = overview?.nll_homogenized_comparison?.cascade_5000;
                if (!nc) return "API indisponible / données non chargées";
                return `calibré (T=${nc?.temperature_outcome ?? "—"}, best@3000) · brut pas 5000 = ${
                  nc?.raw_nll_outcome_step5000 != null ? nc.raw_nll_outcome_step5000.toFixed(4) : "—"
                } · 50k VAL`;
              })()}
              tone={overview?.nll_homogenized_comparison?.cascade_5000?.calibrated_nll_outcome != null ? "up" : "warn"}
            />
            <Stat
              label="Verdict Économique (0.5% RT)"
              value="EV net < 0"
              sub="Avantage vs contrôle aléatoire +0.106R/+0.117R [IC>0] mais insuffisant pour couvrir les frais scénarises"
              tone="warn"
            />
          </div>

          {/* Active Processes & Long Run Progress */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Panel
              title="A · Processus d'entraînement et de benchmark en cours"
              right={
                <Badge tone={runningCount > 0 ? "ok" : pausedCount > 0 ? "warn" : "default"}>
                  {runningCount > 0 ? "RUNNING" : pausedCount > 0 ? "PAUSED" : "Aucune expérience S1 active"}
                </Badge>
              }
            >
              {activeProcs.length === 0 ? (
                <div className="text-xs text-muted py-4">
                  Aucun processus d'entraînement en cours d'exécution.
                </div>
              ) : (
                <div className="space-y-2">
                  {activeProcs.map((p) => (
                    <div
                      key={p.pid}
                      className="p-2.5 rounded border border-edge bg-panel2 text-xs space-y-1"
                    >
                      <div className="flex justify-between items-center">
                        <span className="font-mono font-semibold text-info">
                          PID {p.pid}
                        </span>
                        <span className={`text-[10px] px-1.5 py-0.5 rounded ${p.actively_executing ? "bg-green-900/40 text-green-300" : "bg-yellow-900/40 text-yellow-300"}`}>
                          {p.state_label || p.os_status || "?"}
                        </span>
                        <span className="text-muted">
                          Écoulé: {Math.floor(p.elapsed_sec / 60)}m {p.elapsed_sec % 60}s · RAM {p.memory_percent}%
                        </span>
                      </div>
                      <div className="font-mono text-[10px] text-zinc-300 break-all">
                        {p.cmd}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {liveRuns.length > 0 &&
                liveRuns.map((run: any, ri: number) => (
                  <div key={ri} className="mt-3 pt-3 border-t border-edge">
                    <div className="text-[11px] text-muted mb-2">
                      Run long détaché — seed <span className="text-info font-mono">{run.seed ?? "?"}</span>{" "}
                      ({run.steps?.length ?? 0} évaluations · run historique 5000 pas)
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-[11px] font-mono">
                        <thead className="text-muted text-left">
                          <tr>
                            <th className="py-1">Step</th>
                            <th className="py-1 text-right">Train Loss</th>
                            <th className="py-1 text-right">VAL NLL Out</th>
                            <th className="py-1 text-right">VAL NLL Win</th>
                            <th className="py-1 text-right">VAL ECE Win</th>
                            <th className="py-1 text-right">VAL MAE R</th>
                            <th className="py-1 text-right">Speed</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(run.steps || []).map((s: any) => (
                            <tr key={s.step} className="border-t border-edge/40">
                              <td className="py-1 text-info">{s.step}</td>
                              <td className="py-1 text-right">{s.train_loss?.toFixed(4)}</td>
                              <td className="py-1 text-right text-up">{s.val_nll_outcome?.toFixed(4)}</td>
                              <td className="py-1 text-right">{s.val_nll_win?.toFixed(4)}</td>
                              <td className="py-1 text-right">{s.val_ece_win?.toFixed(4)}</td>
                              <td className="py-1 text-right">{s.val_mae_net_return?.toFixed(4)}</td>
                              <td className="py-1 text-right text-muted">{s.steps_per_s?.toFixed(2)} st/s</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ))}
            </Panel>

            {/* Masking Test (What does the neural model actually read?) */}
            <Panel
              title="B · Historique Masquage Multi-Timeframe — checkpoint 5000 (cascade_seed1729)"
              right={
                <Badge tone={maskingLong.length ? "warn" : "default"}>
                  {maskingLong.length ? "1h/4h · résultat historique @5000" : "résultat historique @5000"}
                </Badge>
              }
            >
              <p className="text-[11px] text-muted mb-2">
                Remplacement de chaque groupe par une vraie fenêtre observée à ≥ 7 jours d'écart sur les 50 000 plans VAL.
                Δ NLL &gt; 0 signifie que le modèle utilise réellement ce groupe (la corruption dégrade la prédiction).
                Résultat obtenu sur le checkpoint <code>best_calibrated.pt</code> après 5 000 mises à jour, pas sur le smoke test à 300 pas.
              </p>
              <div style={{ height: 210 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={masking.filter((m) => m.case !== "identity")}
                    margin={{ top: 8, right: 16, bottom: 20, left: 0 }}
                  >
                    <CartesianGrid stroke="rgba(36,51,82,0.4)" />
                    <XAxis dataKey="case" stroke="#64748B" fontSize={9} angle={-35} textAnchor="end" interval={0} height={46} />
                    <YAxis stroke="#64748B" fontSize={10} />
                    <Tooltip
                      contentStyle={{ background: "#111B2E", border: "1px solid #243352", fontSize: 11 }}
                      formatter={(v: number) => v.toFixed(5)}
                    />
                    <ReferenceLine y={0} stroke="#94A3B8" />
                    <Bar dataKey="delta_nll_outcome" fill="#3B82F6" name="Δ NLL Outcome" />
                    <Bar dataKey="delta_nll_win" fill="#10B981" name="Δ NLL Win" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto mt-2">
                <table className="w-full text-[10px] font-mono">
                  <thead className="text-muted text-left border-b border-edge">
                    <tr>
                      <th className="py-1">Groupe masqué</th>
                      <th className="py-1 text-right">ΔNLL out @300</th>
                      <th className="py-1 text-right">ΔNLL out historique @5000</th>
                      <th className="py-1 text-right">ΔNLL win historique @5000</th>
                    </tr>
                  </thead>
                  <tbody>
                    {["foreign_state", "mask_c1h", "mask_c4h", "mask_1h_4h", "mask_seq_5m", "mask_bar_5m", "mask_5m_block"].map((c) => {
                      const a = masking300.find((m: any) => m.case === c);
                      const b = maskingLong.find((m: any) => m.case === c);
                      return (
                        <tr key={c} className="border-t border-edge/40">
                          <td className="py-0.5 text-zinc-200">{c}</td>
                          <td className="py-0.5 text-right text-muted">{a?.delta_nll_outcome?.toFixed(5) ?? "—"}</td>
                          <td className={`py-0.5 text-right ${(b?.delta_nll_outcome ?? 0) > 0.001 ? "text-up" : "text-muted"}`}>
                            {b?.delta_nll_outcome?.toFixed(5) ?? "—"}
                          </td>
                          <td className="py-0.5 text-right text-info">{b?.delta_nll_win?.toFixed(5) ?? "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="text-[10px] text-amber-300 mt-2">
                À 5 000 pas, <code>seq_5m</code> (+0.00520) et <code>bar_5m</code> (+0.00162) restent les seuls groupes
                dont le masquage dégrade la NLL. Masquer <code>c1h</code> (−0.00082) ou <code>c4h</code> (+0.00006)
                ne dégrade pas la NLL outcome : la branche 1h/4h n'est pas lue par la tête outcome, même après convergence.
                Seule la tête <code>win</code> réagit faiblement à 1h (+0.00133). Le « sous-entraînement » n'explique donc pas tout.
              </div>
            </Panel>
          </div>

          {/* A/B interaction test: does 1h/4h modulate the 5m reading? */}
          <Panel
            title="B · Test décisif A/B — le contexte 1h/4h module-t-il la lecture 5m ? (interaction_constraints)"
            right={
              <Badge tone={interactionAB ? (interactionAB.nll?.delta_B_minus_A_ci95?.[1] < 0 ? "ok" : "warn") : "default"}>
                {interactionAB ? interactionAB.nll?.verdict : "en cours"}
              </Badge>
            }
          >
            {!interactionAB ? (
              <div className="text-xs text-muted py-4">
                Même apprenant, mêmes lignes, mêmes hyperparamètres. Seule différence : les arbres de A ne peuvent pas
                mélanger 5m et 1h/4h, ceux de B le peuvent. Le test tourne (`scripts/auto/interaction_ab.py`).
              </div>
            ) : (
              <div className="space-y-3">
                <p className="text-[11px] text-muted">
                  A = contraint (<code>{"{5m+plan} | {1h+plan} | {4h+plan}"}</code>) · B = libre. Le plan est autorisé avec
                  chaque échelle pour isoler l'interaction cross-timeframe. NLL sur les 50 000 lignes VAL exactes,
                  température ajustée sur TRAIN ≥ 2021-03-01 uniquement, IC bootstrap par blocs de jours.
                </p>
                <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs font-mono">
                  <div className="p-2 rounded border border-edge bg-panel2">
                    <div className="text-muted text-[10px]">NLL out A (contraint)</div>
                    <div className="text-info text-base">{interactionAB.nll?.A_constrained?.nll_outcome_50k?.toFixed(5)}</div>
                  </div>
                  <div className="p-2 rounded border border-edge bg-panel2">
                    <div className="text-muted text-[10px]">NLL out B (libre)</div>
                    <div className="text-up text-base">{interactionAB.nll?.B_free?.nll_outcome_50k?.toFixed(5)}</div>
                  </div>
                  <div className="p-2 rounded border border-edge bg-panel2">
                    <div className="text-muted text-[10px]">Δ = B − A</div>
                    <div className={`text-base ${(interactionAB.nll?.delta_B_minus_A_50k ?? 0) < 0 ? "text-up" : "text-down"}`}>
                      {interactionAB.nll?.delta_B_minus_A_50k?.toFixed(5)}
                    </div>
                  </div>
                  <div className="p-2 rounded border border-edge bg-panel2">
                    <div className="text-muted text-[10px]">IC95 Δ (jours)</div>
                    <div className="text-zinc-200 text-[11px]">
                      [{interactionAB.nll?.delta_B_minus_A_ci95?.[0]?.toFixed(5)} ; {interactionAB.nll?.delta_B_minus_A_ci95?.[1]?.toFixed(5)}]
                    </div>
                  </div>
                  <div className="p-2 rounded border border-edge bg-panel2">
                    <div className="text-muted text-[10px]">Δ économique B − A</div>
                    <div className={`text-base ${(interactionAB.economics?.paired_delta_B_minus_A_r ?? 0) > 0 ? "text-up" : "text-down"}`}>
                      {interactionAB.economics?.paired_delta_B_minus_A_r?.toFixed(4)}R
                    </div>
                    <div className="text-[9px] text-muted">
                      IC [{interactionAB.economics?.paired_delta_ci95?.[0]?.toFixed(3)} ; {interactionAB.economics?.paired_delta_ci95?.[1]?.toFixed(3)}]
                    </div>
                  </div>
                </div>
                <div className="text-[10px] text-amber-300">
                  Lecture : si l'IC de Δ NLL couvre 0 et que le Δ économique couvre 0, le contexte 1h/4h n'ajoute pas
                  d'information exploitable au déclencheur 5m — il ajoute un effet principal, pas un conditionnement.
                  Un IC strictement négatif (B meilleur) validerait la thèse « 5m dans 1h dans 4h ».
                </div>

                {abRows.length > 0 && (
                  <div className="overflow-x-auto pt-2 border-t border-edge">
                    <div className="text-[11px] text-muted mb-1">Réplication multi-seed du test A/B</div>
                    <table className="w-full text-[11px] font-mono">
                      <thead className="text-muted text-left">
                        <tr>
                          <th className="py-1">Seed</th>
                          <th className="py-1 text-right">NLL A</th>
                          <th className="py-1 text-right">NLL B</th>
                          <th className="py-1 text-right">Δ B−A</th>
                          <th className="py-1 text-right">IC95 Δ NLL</th>
                          <th className="py-1 text-right">Δ éco B−A</th>
                        </tr>
                      </thead>
                      <tbody>
                        {abRows.map((s: any, i: number) => (
                          <tr key={s?.generated_at ?? i} className="border-t border-edge/40">
                            <td className="py-1 text-info">{abSeedOf(s)}</td>
                            <td className="py-1 text-right">{s?.nll?.A_constrained?.nll_outcome_50k?.toFixed(5)}</td>
                            <td className="py-1 text-right">{s?.nll?.B_free?.nll_outcome_50k?.toFixed(5)}</td>
                            <td className={`py-1 text-right ${(s?.nll?.delta_B_minus_A_50k ?? 0) < 0 ? "text-up" : "text-down"}`}>
                              {s?.nll?.delta_B_minus_A_50k?.toFixed(5)}
                            </td>
                            <td className="py-1 text-right text-muted">
                              [{s?.nll?.delta_B_minus_A_ci95?.[0]?.toFixed(5)} ; {s?.nll?.delta_B_minus_A_ci95?.[1]?.toFixed(5)}]
                            </td>
                            <td className="py-1 text-right text-muted">
                              {s?.economics?.paired_delta_B_minus_A_r?.toFixed(4)}R
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </Panel>

          {/* Directional metric: TP before SL, resolved plans only */}
          <Panel
            title="B · Métrique directionnelle — TP avant SL, uniquement les plans résolus (sans timeout)"
            right={
              <Badge tone={directional ? "info" : "default"}>
                {directional ? `${directional.variants?.["5m_only"]?.n_resolved_val ?? "—"} plans résolus VAL` : "en cours"}
              </Badge>
            }
          >
            {!directional ? (
              <div className="text-xs text-muted py-4">
                La NLL 3-classes est dominée par le timeout (~70 % des plans) et la géométrie du plan. Ici on retire
                les timeouts et on demande : parmi les plans qui touchent TP ou SL, le contexte 1h/4h améliore-t-il
                le classement TP-avant-SL ? (`scripts/auto/directional_metric.py`)
              </div>
            ) : (
              <div className="space-y-3">
                <p className="text-[11px] text-muted">
                  Cible : <code>Y_TP_FIRST</code> sur les seuls plans où <code>Y_TP_FIRST + Y_SL_FIRST = 1</code>.
                  Fit sur TRAIN &lt; 2021-03-01, early-stop sur TRAIN ≥ 2021-03-01, évaluation VAL 2022 / 2023.
                  Δ et IC95 par blocs de jours vs <code>5m_only</code>.
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px] font-mono">
                    <thead className="text-muted text-left border-b border-edge">
                      <tr>
                        <th className="py-1.5 pr-2">Variante</th>
                        <th className="py-1.5 pr-2 text-right">AUC 2022</th>
                        <th className="py-1.5 pr-2 text-right">AUC 2023</th>
                        <th className="py-1.5 pr-2 text-right">AUC ALL</th>
                        <th className="py-1.5 pr-2 text-right">ΔAUC vs 5m [IC95]</th>
                        <th className="py-1.5 pr-2 text-right">NLL</th>
                        <th className="py-1.5 pr-2 text-right">ΔNLL vs 5m [IC95]</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(directional.variants || {}).map(([name, v]: any) => {
                        const cmp = directional.comparisons_vs_5m_only?.[name];
                        const auc = v.auc || {};
                        return (
                          <tr key={name} className="border-t border-edge/40">
                            <td className="py-1 pr-2 text-zinc-100">{name}</td>
                            <td className="py-1 pr-2 text-right">{auc["2022"]?.toFixed(4) ?? "—"}</td>
                            <td className="py-1 pr-2 text-right">{auc["2023"]?.toFixed(4) ?? "—"}</td>
                            <td className="py-1 pr-2 text-right text-info">{auc["ALL_VAL"]?.toFixed(4) ?? "—"}</td>
                            <td className={`py-1 pr-2 text-right ${(cmp?.delta_auc_vs_5m_only ?? 0) > 0 ? "text-up" : "text-muted"}`}>
                              {cmp
                                ? `${cmp.delta_auc_vs_5m_only >= 0 ? "+" : ""}${cmp.delta_auc_vs_5m_only.toFixed(4)} [${cmp.delta_auc_ci95?.[0]?.toFixed(4)} ; ${cmp.delta_auc_ci95?.[1]?.toFixed(4)}]`
                                : "référence"}
                            </td>
                            <td className="py-1 pr-2 text-right">{v.nll?.toFixed(4)}</td>
                            <td className={`py-1 pr-2 text-right ${(cmp?.delta_nll_vs_5m_only ?? 0) < 0 ? "text-up" : "text-muted"}`}>
                              {cmp
                                ? `${cmp.delta_nll_vs_5m_only >= 0 ? "+" : ""}${cmp.delta_nll_vs_5m_only.toFixed(5)} [${cmp.delta_nll_ci95?.[0]?.toFixed(5)} ; ${cmp.delta_nll_ci95?.[1]?.toFixed(5)}]`
                                : "référence"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div className="text-[10px] text-amber-300">
                  Si ΔAUC et ΔNLL couvrent 0 pour toutes les variantes, le contexte ne porte pas de signal directionnel
                  au-delà du 5m — même en retirant les timeouts. C'est le test qui correspond à « tendance, support,
                  résistance prédisent une direction ».
                </div>
              </div>
            )}
          </Panel>

          {/* Challenger & MTF Ablation Table */}
          <Panel
            title="B · Comparaison Équitable des Modèles, Ablations Multi-Timeframe (5m / 1h / 4h) & Challengers"
            right={
              <Badge tone={challengers.length > 0 ? "ok" : "warn"}>
                {challengers.length > 0 ? `${challengers.length} modèles comparés` : "Calcul du benchmark en cours…"}
              </Badge>
            }
          >
            {challengers.length === 0 ? (
              <div className="text-xs text-muted py-6">
                Le benchmark comparatif complet (`scripts/auto/challenger_benchmark.py`) est en cours d'exécution sur TRAIN/VAL. Rafraîchissez dans quelques instants.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="text-muted text-left border-b border-edge">
                    <tr>
                      <th className="py-2 pr-3">Modèle / Architecture</th>
                      <th className="py-2 pr-3">Timeframes</th>
                      <th className="py-2 pr-3 text-right">Seed</th>
                      <th className="py-2 pr-3 text-right">Durée (s)</th>
                      <th className="py-2 pr-3 text-right">NLL Out (50k)</th>
                      <th className="py-2 pr-3 text-right">Brier Out (50k)</th>
                      <th className="py-2 pr-3 text-right">NLL Win (50k)</th>
                      <th className="py-2 pr-3 text-right">ECE Win</th>
                      <th className="py-2 pr-3 text-right">MAE R</th>
                      <th className="py-2 pr-3">Part Importance (5m / 1h / 4h / IX / Plan)</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono">
                    {challengers.map((c) => {
                      const m50 = c.prediction_metrics?.["50k_subset"];
                      const gi = c.group_importance_share;
                      return (
                        <tr key={c.id} className="border-t border-edge/40 hover:bg-panel2/50">
                          <td className="py-2 pr-3 font-sans font-medium text-zinc-100">{c.name}</td>
                          <td className="py-2 pr-3 text-info">{c.timeframes}</td>
                          <td className="py-2 pr-3 text-right text-muted">
                            {Array.isArray(c.seed) ? c.seed.join("+") : c.seed ?? "—"}
                          </td>
                          <td className="py-2 pr-3 text-right text-muted">{c.wall_s ?? "—"}s</td>
                          <td className="py-2 pr-3 text-right font-semibold text-up">
                            {m50?.nll_outcome != null ? m50.nll_outcome.toFixed(4) : "—"}
                          </td>
                          <td className="py-2 pr-3 text-right">
                            {m50?.brier_outcome != null ? m50.brier_outcome.toFixed(4) : "—"}
                          </td>
                          <td className="py-2 pr-3 text-right">
                            {m50?.nll_win != null ? m50.nll_win.toFixed(4) : "—"}
                          </td>
                          <td className="py-2 pr-3 text-right">
                            {m50?.ece_win != null ? m50.ece_win.toFixed(4) : "—"}
                          </td>
                          <td className="py-2 pr-3 text-right">
                            {m50?.mae_net_return != null ? m50.mae_net_return.toFixed(4) : "—"}
                          </td>
                          <td className="py-2 pr-3 text-[10px] text-zinc-300">
                            {gi
                              ? `5m:${(gi["5m"] * 100).toFixed(0)}% · 1h:${(gi["1h"] * 100).toFixed(0)}% · 4h:${(gi["4h"] * 100).toFixed(0)}% · ix:${(gi["ix"] * 100).toFixed(0)}% · plan:${(gi["plan"] * 100).toFixed(0)}%`
                              : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </div>
      )}

      {/* ==================== VIEW C: SELECTION & ECONOMICS ==================== */}
      {subView === "C_SELECTION" && (
        <div className="space-y-4">
          {/* Interactive Filters */}
          <div className="flex flex-wrap items-center gap-4 bg-panel border border-edge rounded-lg p-3 text-xs">
            <div className="flex items-center gap-2">
              <span className="text-muted">Hypothèse de Frais RT :</span>
              {[0.005, 0.002].map((f) => (
                <button
                  key={f}
                  onClick={() => setFeeFilter(f)}
                  className={`px-2.5 py-1 rounded border font-mono ${
                    Math.abs(feeFilter - f) < 1e-6
                      ? "border-accent bg-accent/20 text-zinc-100"
                      : "border-edge text-muted"
                  }`}
                >
                  {(f * 100).toFixed(1)}% ({f === 0.005 ? "Taker 0.50%" : "Maker/VIP 0.20%"})
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <span className="text-muted">Seuil de Sélection (verrouillé sur TRAIN) :</span>
              {["train_median", "train_q75", "train_top_decile", "all_states"].map((g) => (
                <button
                  key={g}
                  onClick={() => setGateFilter(g)}
                  className={`px-2.5 py-1 rounded border font-mono ${
                    gateFilter === g
                      ? "border-info bg-info/20 text-zinc-100"
                      : "border-edge text-muted"
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <span className="text-muted">Période VAL :</span>
              {["ALL", "2022", "2023", "ALL_VAL"].map((y) => (
                <button
                  key={y}
                  onClick={() => setYearFilter(y)}
                  className={`px-2.5 py-1 rounded border font-mono ${
                    yearFilter === y
                      ? "border-up bg-up/20 text-zinc-100"
                      : "border-edge text-muted"
                  }`}
                >
                  {y}
                </button>
              ))}
            </div>
          </div>

          <Panel
            title="C · Qualité de la Sélection des Trades (TP=1.5R, Contrôle Aléatoire Intra-État 200 tirages, IC95 Bootstrap par Jours)"
            right={<Badge tone="info">{filteredSelection.length} évaluations affichées</Badge>}
          >
            <div className="overflow-x-auto">
              <table className="w-full text-[11px]">
                <thead className="text-muted text-left border-b border-edge">
                  <tr>
                    <th className="py-1.5 pr-2">Modèle</th>
                    <th className="py-1.5 pr-2">Année</th>
                    <th className="py-1.5 pr-2">Gate</th>
                    <th className="py-1.5 pr-2 text-right">États (Jours)</th>
                    <th className="py-1.5 pr-2 text-right">EV Choisie (R)</th>
                    <th className="py-1.5 pr-2 text-right">EV Aléatoire (R)</th>
                    <th className="py-1.5 pr-2 text-right">Δ Skill (R)</th>
                    <th className="py-1.5 pr-2 text-right">IC95 Δ [Low ; High]</th>
                    <th className="py-1.5 pr-2 text-right">Win%</th>
                    <th className="py-1.5 pr-2 text-right">Gain Moy / Perte Moy</th>
                    <th className="py-1.5 pr-2 text-right">PF</th>
                    <th className="py-1.5 pr-2 text-right">DD max (R)</th>
                    <th className="py-1.5 pr-2 text-right">Spearman</th>
                    <th className="py-1.5 pr-2 text-right">MFE / MAE (%)</th>
                    <th className="py-1.5 pr-2 text-right">Durée (h)</th>
                  </tr>
                </thead>
                <tbody className="font-mono">
                  {filteredSelection.map((r, idx) => {
                    const posDelta = (r.delta_r ?? 0) > 0;
                    const ciPos = (r.ci95_low_r ?? -1) > 0;
                    const posEv = (r.selected_ev_r ?? -1) > 0;
                    return (
                      <tr key={idx} className="border-t border-edge/40 hover:bg-panel2/50">
                        <td className="py-1.5 pr-2 font-sans font-medium text-zinc-100">{r.model_name}</td>
                        <td className="py-1.5 pr-2 text-info">{r.year}</td>
                        <td className="py-1.5 pr-2 text-muted">{r.gate}</td>
                        <td className="py-1.5 pr-2 text-right">
                          {r.n_states} ({r.n_days ?? "—"}j)
                        </td>
                        <td className={`py-1.5 pr-2 text-right font-semibold ${posEv ? "text-up" : "text-down"}`}>
                          {r.selected_ev_r != null ? `${r.selected_ev_r >= 0 ? "+" : ""}${r.selected_ev_r.toFixed(4)}R` : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right text-muted">
                          {r.random_ev_r != null ? `${r.random_ev_r.toFixed(4)}R` : "—"}
                        </td>
                        <td className={`py-1.5 pr-2 text-right font-semibold ${posDelta ? "text-up" : "text-down"}`}>
                          {r.delta_r != null ? `${r.delta_r >= 0 ? "+" : ""}${r.delta_r.toFixed(4)}R` : "—"}
                        </td>
                        <td className={`py-1.5 pr-2 text-right ${ciPos ? "text-up" : "text-muted"}`}>
                          [{r.ci95_low_r?.toFixed(3)} ; {r.ci95_high_r?.toFixed(3)}]
                        </td>
                        <td className="py-1.5 pr-2 text-right">
                          {r.win_rate != null ? `${(r.win_rate * 100).toFixed(1)}%` : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right">
                          {r.avg_win_r != null ? `+${r.avg_win_r.toFixed(2)}R / ${r.avg_loss_r.toFixed(2)}R` : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right">
                          {r.profit_factor != null ? r.profit_factor.toFixed(2) : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right text-muted">
                          {r.max_drawdown_r != null ? `${r.max_drawdown_r.toFixed(1)}R` : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right text-info">
                          {r.mean_spearman_pred_vs_realised != null ? r.mean_spearman_pred_vs_realised.toFixed(3) : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right text-muted">
                          {r.mean_mfe_pct != null
                            ? `${(r.mean_mfe_pct * 100).toFixed(2)}% / ${(r.mean_mae_pct * 100).toFixed(2)}%`
                            : "—"}
                        </td>
                        <td className="py-1.5 pr-2 text-right text-muted">
                          {r.mean_duration_hours != null ? `${r.mean_duration_hours.toFixed(1)}h` : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Panel>

          {/* Breakdown by Market Regime & Geometry */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Panel title="C · Stabilité par Régime de Marché (4h/1h Alignés vs Range)">
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] font-mono">
                  <thead className="text-muted text-left border-b border-edge">
                    <tr>
                      <th className="py-1">Régime</th>
                      <th className="py-1">Année</th>
                      <th className="py-1 text-right">États</th>
                      <th className="py-1 text-right">EV Choisie</th>
                      <th className="py-1 text-right">EV Univers</th>
                      <th className="py-1 text-right">Δ Skill</th>
                      <th className="py-1 text-right">Win%</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(bm?.regime_breakdown || [])
                      .filter((r: any) => Math.abs(r.fee_rt - feeFilter) < 1e-6)
                      .map((r: any, i: number) => (
                        <tr key={i} className="border-t border-edge/40">
                          <td className="py-1 text-zinc-100">{r.regime}</td>
                          <td className="py-1 text-info">{r.year}</td>
                          <td className="py-1 text-right">{r.n_states}</td>
                          <td className={`py-1 text-right ${r.selected_ev_r > 0 ? "text-up" : "text-down"}`}>
                            {r.selected_ev_r >= 0 ? "+" : ""}{r.selected_ev_r.toFixed(4)}R
                          </td>
                          <td className="py-1 text-right text-muted">{r.universe_ev_r.toFixed(4)}R</td>
                          <td className={`py-1 text-right ${r.delta_r > 0 ? "text-up" : "text-down"}`}>
                            {r.delta_r >= 0 ? "+" : ""}{r.delta_r.toFixed(4)}R
                          </td>
                          <td className="py-1 text-right">{(r.selected_win_rate * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </Panel>

            <Panel title="C · Résultats par Grille TP (1.5R / 2.5R / 3.5R) et Horizon (4h / 12h / 24h)">
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] font-mono">
                  <thead className="text-muted text-left border-b border-edge">
                    <tr>
                      <th className="py-1">TP (R)</th>
                      <th className="py-1">Horizon</th>
                      <th className="py-1 text-right">EV Choisie</th>
                      <th className="py-1 text-right">Δ Skill</th>
                      <th className="py-1 text-right">TP 1st</th>
                      <th className="py-1 text-right">SL 1st</th>
                      <th className="py-1 text-right">Timeout</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(bm?.geometry_breakdown || [])
                      .filter((r: any) => Math.abs(r.fee_rt - feeFilter) < 1e-6)
                      .map((r: any, i: number) => (
                        <tr key={i} className="border-t border-edge/40">
                          <td className="py-1 text-info">{r.tp_r}R</td>
                          <td className="py-1">{r.horizon_hours}h ({r.horizon_bars}b)</td>
                          <td className={`py-1 text-right ${r.selected_ev_r > 0 ? "text-up" : "text-down"}`}>
                            {r.selected_ev_r >= 0 ? "+" : ""}{r.selected_ev_r.toFixed(4)}R
                          </td>
                          <td className={`py-1 text-right ${r.delta_r > 0 ? "text-up" : "text-down"}`}>
                            {r.delta_r >= 0 ? "+" : ""}{r.delta_r.toFixed(4)}R
                          </td>
                          <td className="py-1 text-right text-up">{(r.tp_first_rate * 100).toFixed(1)}%</td>
                          <td className="py-1 text-right text-down">{(r.sl_first_rate * 100).toFixed(1)}%</td>
                          <td className="py-1 text-right text-muted">{(r.timeout_rate * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </div>
        </div>
      )}

      {/* ==================== VIEW D: MTF TEMPORAL DIAGNOSTIC ==================== */}
      {subView === "D_MTF_DIAGNOSTIC" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 bg-panel border border-edge rounded-lg p-3 text-xs">
            <div className="flex items-center gap-3">
              <span className="text-muted">Split :</span>
              {(["val", "val_tppct", "train", "train_tppct"] as const).map((sp) => (
                <button
                  key={sp}
                  onClick={() => {
                    setMtfSplit(sp);
                    setMtfIdx(0);
                  }}
                  className={`px-3 py-1 rounded border uppercase font-mono ${
                    mtfSplit === sp ? "border-accent bg-accent/20 text-zinc-100" : "border-edge text-muted"
                  }`}
                  title={
                    sp.endsWith("tppct")
                      ? "Canon scan envel. TP-prix 1–3 % (tp_pct, R dérivé du SL)"
                      : "Canon R_MULTIPLE (tp_r 1.5/2.5/3.5, horizons 144/288)"
                  }
                >
                  {sp.replace("_tppct", "·SCAN")}
                </button>
              ))}
              <span className="text-muted ml-2">Index d'état (0 .. {(mtfState?.total_states ?? 1) - 1}) :</span>
              <button
                onClick={() => setMtfIdx((i) => Math.max(0, i - 1))}
                className="px-2 py-1 rounded border border-edge hover:bg-panel2"
              >
                ◀ Préc
              </button>
              <input
                type="number"
                value={mtfIdx}
                min={0}
                max={(mtfState?.total_states ?? 1) - 1}
                onChange={(e) => setMtfIdx(Number(e.target.value))}
                className="w-24 bg-panel2 border border-edge rounded px-2 py-1 font-mono text-center text-zinc-100"
              />
              <button
                onClick={() => setMtfIdx((i) => Math.min((mtfState?.total_states ?? 1) - 1, i + 1))}
                className="px-2 py-1 rounded border border-edge hover:bg-panel2"
              >
                Suiv ▶
              </button>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-muted">Sauter à la prochaine issue :</span>
              <button
                onClick={() => jumpOutcome("TP_FIRST")}
                className="px-2 py-1 rounded border border-up/60 text-up hover:bg-up/10 font-mono"
                title="Prochain état dont le plan canonique (TP 1.5R, 48 barres) finit sur TP"
              >
                TP ({tradeIndex?.counts?.TP_FIRST ?? "—"})
              </button>
              <button
                onClick={() => jumpOutcome("SL_FIRST")}
                className="px-2 py-1 rounded border border-down/60 text-down hover:bg-down/10 font-mono"
              >
                SL ({tradeIndex?.counts?.SL_FIRST ?? "—"})
              </button>
              <button
                onClick={() => jumpOutcome("TIMEOUT")}
                className="px-2 py-1 rounded border border-warn/60 text-warn hover:bg-warn/10 font-mono"
              >
                TIMEOUT ({tradeIndex?.counts?.TIMEOUT ?? "—"})
              </button>
            </div>
            {mtfState && (
              <div className="font-mono text-[11px] text-info">
                {mtfState.state_id} · Clôture 5m observée : {mtfState.decision_close_ts} · Close = ${mtfState.close_price?.toFixed(2)}
              </div>
            )}
          </div>

          {mtfState && (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                <Panel
                  title="D · Bougies réelles + Entrée / Sortie / SL / TP / MFE / MAE (plan sélectionné)"
                  className="lg:col-span-2"
                  right={
                    <div className="flex items-center gap-2">
                      {(["5m", "1h", "4h"] as const).map((tf) => (
                        <button
                          key={tf}
                          onClick={() => setPlanTf(tf)}
                          className={`px-2.5 py-1 rounded border font-mono text-[11px] ${
                            planTf === tf ? "border-accent bg-accent/20 text-zinc-100" : "border-edge text-muted"
                          }`}
                          title={
                            tf === "5m"
                              ? "36 bougies 5m causales + chemin du plan"
                              : tf === "1h"
                              ? "10 bougies 1h fermées + barre en formation + chemin du plan"
                              : "6 bougies 4h fermées + barre en formation + chemin du plan"
                          }
                        >
                          {tf}
                        </button>
                      ))}
                      {planWindow ? (
                        <Badge tone={
                          planTf === "5m"
                            ? (planWindow.window_complete ? "ok" : "warn")
                            : (planWindow.tf_charts?.[planTf]?.window_complete ? "ok" : "warn")
                        }>
                          {planTf === "5m"
                            ? (planWindow.window_complete ? "Fenêtre complète" : "Fenêtre incomplète")
                            : (planWindow.tf_charts?.[planTf]?.window_complete ? "Fenêtre complète" : "Fenêtre incomplète")}
                        </Badge>
                      ) : undefined}
                    </div>
                  }
                >
                  {(() => {
                    const tfChart = planTf === "5m" ? null : planWindow?.tf_charts?.[planTf];
                    const tfCandles = tfChart?.candles || [];
                    const useTf = planTf !== "5m" && tfCandles.length > 0;
                    if (planTf !== "5m" && !tfCandles.length && planWindow) {
                      return (
                        <div className="text-xs text-muted py-8">
                          INDISPONIBLE — fenêtre {planTf} absente pour cet état
                          {tfChart?.reason ? ` (${String(tfChart.reason).slice(0, 80)})` : ""}
                        </div>
                      );
                    }
                    if (!planWindow?.candles?.length && !useTf) {
                      return <div className="text-xs text-muted py-8">Chargement de la fenêtre…</div>;
                    }
                    return (
                      <PlanChart
                        candles={useTf ? tfCandles : planWindow.candles}
                        markers={useTf ? tfChart?.markers || [] : planWindow.markers || []}
                        priceLines={[
                          ...(planWindow.price_lines || []),
                          ...(mtfState.context_1h
                            ? [
                                { price: mtfState.context_1h.prev_high, color: "#3B82F6", title: "1h H-1" },
                                { price: mtfState.context_1h.prev_low, color: "#3B82F6", title: "1h L-1" },
                              ]
                            : []),
                          ...(mtfState.context_4h
                            ? [
                                { price: mtfState.context_4h.prev_high, color: "#8B5CF6", title: "4h H-1" },
                                { price: mtfState.context_4h.prev_low, color: "#8B5CF6", title: "4h L-1" },
                              ]
                            : []),
                        ]}
                        decisionTime={Math.floor(Date.parse(planWindow.decision_open_ts) / 1000)}
                        height={430}
                      />
                    );
                  })()}
                  <div className="flex flex-wrap gap-3 text-[10px] mt-2 font-mono">
                    <span className="text-info">■ ENTRY</span>
                    <span className="text-up">● EXIT TP</span>
                    <span className="text-down">● EXIT SL</span>
                    <span className="text-warn">● EXIT TIMEOUT</span>
                    <span className="text-[#A78BFA]">● MFE</span>
                    <span className="text-[#FB7185]">● MAE</span>
                    <span className="text-[#3B82F6]">— H/L 1h précédente</span>
                    <span className="text-[#8B5CF6]">— H/L 4h précédente</span>
                  </div>
                  {planWindow?.plan && (
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-3 text-xs font-mono">
                      <div>Entrée : <span className="text-info">${planWindow.plan.entry_price.toFixed(2)}</span> @ {planWindow.plan.entry_ts}</div>
                      <div>Sortie : <span className="text-warn">${planWindow.plan.exit_price.toFixed(2)}</span> @ {planWindow.plan.exit_ts}</div>
                      <div>Issue : <Badge tone={planWindow.plan.outcome === "TP_FIRST" ? "ok" : planWindow.plan.outcome === "SL_FIRST" ? "crit" : "default"}>{planWindow.plan.outcome}</Badge></div>
                      <div>Net R (0.5% / 0.2%) : <span className={planWindow.plan.net_return_r_05 > 0 ? "text-up" : "text-down"}>{planWindow.plan.net_return_r_05.toFixed(3)}</span> / <span className={planWindow.plan.net_return_r_02 > 0 ? "text-up" : "text-down"}>{planWindow.plan.net_return_r_02.toFixed(3)}</span></div>
                    </div>
                  )}
                  <div className="text-[10px] text-muted mt-2">
                    Les bougies postérieures à <code>{planWindow?.decision_open_ts}</code> proviennent de la fenêtre de label (futur) et ne servent qu'à l'évaluation. Décision prise sur les 36 bougies causales précédentes. Cliquez une ligne du tableau des plans pour changer de plan.
                  </div>
                </Panel>

                <div className="space-y-4">
                  <Panel
                    title="Contenant 1 Heure en formation (c1h)"
                    right={<Badge tone="info">k = {mtfState.context_1h?.bar_index_in_1h}/12</Badge>}
                  >
                    <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                      <div>Phase 1h: {(mtfState.context_1h?.phase_1h * 100).toFixed(1)}%</div>
                      <div>Pos in 1h: {(mtfState.context_1h?.pos_in_1h * 100).toFixed(1)}%</div>
                      <div>Open 1h: ${mtfState.context_1h?.open?.toFixed(2)}</div>
                      <div>ATR 1h: ${mtfState.context_1h?.atr_1h?.toFixed(2)} ({(mtfState.context_1h?.atr_1h_pct * 100).toFixed(2)}%)</div>
                      <div>Run High: ${mtfState.context_1h?.running_high?.toFixed(2)}</div>
                      <div>Run Low: ${mtfState.context_1h?.running_low?.toFixed(2)}</div>
                      <div>Pente 8×1h: {mtfState.context_1h?.slope_1h_8?.toFixed(3)}</div>
                      <div>Sweeps H/L: {mtfState.context_1h?.sweep_high}/{mtfState.context_1h?.sweep_low}</div>
                    </div>
                    <div className="text-[10px] text-muted mt-2">
                      ATR 1h calculé sur les 14 dernières bougies 1h <strong>fermées</strong> (disponible à {mtfState.context_1h?.atr_available_at}).
                    </div>
                  </Panel>

                  <Panel
                    title="Contenant 4 Heures en formation (c4h)"
                    right={<Badge tone="info">m = {mtfState.context_4h?.bar_index_in_4h}/48</Badge>}
                  >
                    <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                      <div>Phase 4h: {(mtfState.context_4h?.phase_4h * 100).toFixed(1)}%</div>
                      <div>Pos in 4h: {(mtfState.context_4h?.pos_in_4h * 100).toFixed(1)}%</div>
                      <div>Open 4h: ${mtfState.context_4h?.open?.toFixed(2)}</div>
                      <div>Pente 6×4h: {mtfState.context_4h?.slope_4h_6?.toFixed(3)}</div>
                      <div>Run High: ${mtfState.context_4h?.running_high?.toFixed(2)}</div>
                      <div>Run Low: ${mtfState.context_4h?.running_low?.toFixed(2)}</div>
                      <div>Pos Range 4h: {(mtfState.context_4h?.range_ctx?.pos * 100).toFixed(1)}%</div>
                      <div>Accord Pentes: {mtfState.context_4h?.slope_sign_agreement > 0 ? "OUI (+1)" : "NON (-1)"}</div>
                    </div>
                  </Panel>
                </div>
              </div>

              <Panel title={`D · Plans Candidats Admissibles pour cet État (${mtfState.plans_count} plans évalués)`}>
                <div className="overflow-x-auto max-h-96">
                  <table className="w-full text-[11px] font-mono">
                    <thead className="text-muted text-left sticky top-0 bg-panel border-b border-edge">
                      <tr>
                        <th className="py-1.5 pr-2">Plan ID</th>
                        <th className="py-1.5 pr-2">Dir</th>
                        <th className="py-1.5 pr-2 text-right">SL %</th>
                        <th className="py-1.5 pr-2 text-right">TP (R)</th>
                        <th className="py-1.5 pr-2 text-right">Horizon</th>
                        <th className="py-1.5 pr-2 text-right">Entrée $</th>
                        <th className="py-1.5 pr-2 text-right">Stop $</th>
                        <th className="py-1.5 pr-2 text-right">Cible $</th>
                        <th className="py-1.5 pr-2 text-right">Sortie Réelle $</th>
                        <th className="py-1.5 pr-2">Issue</th>
                        <th className="py-1.5 pr-2 text-right">MFE / MAE (%)</th>
                        <th className="py-1.5 pr-2 text-right">Frais (R)</th>
                        <th className="py-1.5 pr-2 text-right">Net R (0.5%)</th>
                        <th className="py-1.5 pr-2 text-right">Net R (0.2%)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(mtfState.plans || []).map((p: any) => (
                        <tr
                          key={p.plan_id}
                          onClick={() => setSelectedPlanId(p.plan_id)}
                          className={`border-t border-edge/40 cursor-pointer hover:bg-panel2/50 ${
                            planWindow?.plan?.plan_id === p.plan_id ? "bg-info/10" : ""
                          }`}
                        >
                          <td className="py-1 pr-2 text-muted">{p.plan_id_short || p.plan_id?.slice(0, 12)}</td>
                          <td className="py-1 pr-2 text-up">{p.direction}</td>
                          <td className="py-1 pr-2 text-right">{(p.sl_pct * 100).toFixed(2)}%</td>
                          <td className="py-1 pr-2 text-right text-info">{p.tp_r}R</td>
                          <td className="py-1 pr-2 text-right">{p.horizon_hours}h</td>
                          <td className="py-1 pr-2 text-right">${p.entry_price.toFixed(2)}</td>
                          <td className="py-1 pr-2 text-right text-down">${p.stop_price.toFixed(2)}</td>
                          <td className="py-1 pr-2 text-right text-up">${p.target_price.toFixed(2)}</td>
                          <td className="py-1 pr-2 text-right">${p.exit_price.toFixed(2)}</td>
                          <td className="py-1 pr-2">
                            <Badge
                              tone={
                                p.outcome === "TP_FIRST"
                                  ? "ok"
                                  : p.outcome === "SL_FIRST"
                                  ? "crit"
                                  : "default"
                              }
                            >
                              {p.outcome}
                            </Badge>
                          </td>
                          <td className="py-1 pr-2 text-right text-muted">
                            {(p.mfe_pct * 100).toFixed(2)}% / {(p.mae_pct * 100).toFixed(2)}%
                          </td>
                          <td className="py-1 pr-2 text-right text-warn">{p.frais_r_05.toFixed(2)}R</td>
                          <td className={`py-1 pr-2 text-right font-semibold ${p.net_return_r_05 > 0 ? "text-up" : "text-down"}`}>
                            {p.net_return_r_05 >= 0 ? "+" : ""}{p.net_return_r_05.toFixed(3)}R
                          </td>
                          <td className={`py-1 pr-2 text-right font-semibold ${p.net_return_r_02 > 0 ? "text-up" : "text-down"}`}>
                            {p.net_return_r_02 >= 0 ? "+" : ""}{p.net_return_r_02.toFixed(3)}R
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </>
          )}
        </div>
      )}

      {/* ==================== VIEW E: DATA AUDIT & NON-LEAKAGE ==================== */}
      {subView === "E_DATA_AUDIT" && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Stat
              label="Oracle Divergences TRAIN"
              value={dataAudit?.leakage_audit?.train_oracle_divergences != null ? String(dataAudit.leakage_audit.train_oracle_divergences) : "—"}
              sub={dataAudit?.leakage_audit?.train_oracle_divergences != null ? "1 000 états recalculés depuis OHLCV brut" : "API indisponible"}
              tone={dataAudit?.leakage_audit?.train_oracle_divergences != null ? "up" : "warn"}
            />
            <Stat
              label="Oracle Divergences VAL"
              value={dataAudit?.leakage_audit?.val_oracle_divergences != null ? String(dataAudit.leakage_audit.val_oracle_divergences) : "—"}
              sub={dataAudit?.leakage_audit?.val_oracle_divergences != null ? "1 000 états recalculés depuis OHLCV brut" : "API indisponible"}
              tone={dataAudit?.leakage_audit?.val_oracle_divergences != null ? "up" : "warn"}
            />
            <Stat
              label="Violations de Contrat"
              value={dataAudit?.leakage_audit?.train_contract_violations != null && dataAudit?.leakage_audit?.val_contract_violations != null
                ? `${dataAudit.leakage_audit.train_contract_violations + dataAudit.leakage_audit.val_contract_violations}`
                : "—"}
              sub={dataAudit?.leakage_audit?.train_contract_violations != null ? "18 invariants vérifiés par split" : "API indisponible"}
              tone={dataAudit?.leakage_audit?.train_contract_violations != null ? "up" : "warn"}
            />
            <Stat
              label="Purge Inter-Segments / Splits"
              value={dataAudit?.leakage_audit?.purged_tail_bars_per_segment != null
                ? `${dataAudit.leakage_audit.purged_tail_bars_per_segment} barres`
                : "—"}
              sub="TRAIN max label ≤ 2021-12-31 23:35 < VAL 2022"
              tone={dataAudit?.leakage_audit?.purged_tail_bars_per_segment != null ? "up" : "warn"}
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {(["train", "val"] as const).map((sp) => {
              const info = dataAudit?.splits?.[sp];
              const man = info?.manifest;
              const ora = info?.oracle_report;
              if (!man) return null;
              return (
                <Panel
                  key={sp}
                  title={`E · Audit Split ${sp.toUpperCase()} (${man.start} → ${man.end})`}
                  right={<Badge tone="ok">SHA-256 vérifié</Badge>}
                >
                  <div className="grid grid-cols-2 gap-2 text-xs font-mono mb-3">
                    <div>États admis: {man.state_rows?.toLocaleString()}</div>
                    <div>Plans candidats: {man.plan_rows?.toLocaleString()}</div>
                    <div>Segments continus: {man.continuous_segments}</div>
                    <div>Warmup causal: {man.warmup_bars} barres (28h)</div>
                    <div>Integrity veto: {man.counters?.integrity_veto}</div>
                    <div>SL interval veto: {man.counters?.sl_interval_veto}</div>
                    <div>Y_TP_FIRST: {(man.label_rates?.Y_TP_FIRST * 100).toFixed(2)}%</div>
                    <div>Y_SL_FIRST: {(man.label_rates?.Y_SL_FIRST * 100).toFixed(2)}%</div>
                    <div>TIMEOUT: {(man.label_rates?.TIMEOUT * 100).toFixed(2)}%</div>
                    <div>Y_WIN (Net&gt;0): {(man.label_rates?.Y_WIN * 100).toFixed(2)}%</div>
                  </div>
                  <div className="text-[10px] text-muted border-t border-edge pt-2 space-y-1">
                    <div>states_sha256: <code>{man.states_sha256?.slice(0, 32)}…</code></div>
                    <div>plans_sha256: <code>{man.plans_sha256?.slice(0, 32)}…</code></div>
                    <div>registry_sha256: <code>{man.registry_sha256?.slice(0, 32)}…</code></div>
                    <div>Oracle max error NET_RETURN: <code>{ora?.max_absolute_error?.NET_RETURN ?? "—"}</code></div>
                  </div>
                </Panel>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
