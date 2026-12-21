#!/usr/bin/env python3
"""Classify catalogue entries by observation timeframe scope.

Classes per strategy:
- OBS_5M / OBS_1H / OBS_4H / OBS_1D: detector can be observed on that TF
  (listed applicable, or general_tf_invariant -> portable to any TF).
- GENERAL: mono-TF logic, portable across timeframes (general_tf_invariant).
- INTER: logic requires >=2 timeframes simultaneously (HTF bias/level +
  LTF trigger, alignment, confluence). Explicit rule below, auditable.
Session-clock strategies are not general (their TF meaning is clock-bound).
Causality for INTER: each TF contributes only its last CLOSED bar at the
decision timestamp (ADAN windows already guarantee this).
"""
import csv, json, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF_ORDER = ["5m", "1h", "4h", "1d"]
SESSION_WORDS = ["Session", "London", "New York", "Asia", "Kill Zone", "Weekend",
                 "Time-of-Day", "Opening Range", "Judas", "AMD", "Session High"]
INTER_WORDS = ["HTF", "LTF", "Triple Screen", "SMT", "Multi-TF", "Multi-Timeframe"]

def is_inter(s):
    if s["family"] == "MULTITIMEFRAME_SESSION":
        return True
    blob = s["name"] + " " + s["causal_rule"]
    return any(w in blob for w in INTER_WORDS)

def is_session_specific(s):
    return any(w in s["name"] for w in SESSION_WORDS)

def classify_strategy(s):
    inter = is_inter(s)
    session = is_session_specific(s)
    general = (not inter) and (not session)
    applicable = list(s["timeframes"])
    obs = []
    for tf in TF_ORDER:
        if tf in applicable or general:
            obs.append(f"OBS_{tf.upper()}")
    combo = "+".join(tf for tf in TF_ORDER if tf in applicable) if inter else None
    return {**s, "applicable_timeframes": applicable,
            "observation_classes": obs,
            "general_tf_invariant": general,
            "session_specific": session,
            "is_inter_timeframe": inter,
            "inter_combo": combo}

def main():
    cats = json.loads((HERE / "catalog_strategies.json").read_text(encoding="utf-8"))
    pats = json.loads((HERE / "catalog_patterns.json").read_text(encoding="utf-8"))
    strategies = [classify_strategy(s) for s in cats["strategies"]]

    # Pattern bases: general mono-TF detectors, per-TF templates already in catalog.
    base_tfs = {}
    for p in pats["patterns"]:
        base_tfs.setdefault(p["base_pattern"], set()).add(p["timeframe"])
    # Inter pattern templates: level/structure on HTF + trigger on LTF.
    inter_templates = []
    struct_bases = sorted({p["base_pattern"] for p in pats["patterns"] if p["category"] == "STRUCTURE"})
    for name in struct_bases:
        for htf, ltf in [("4h", "5m"), ("4h", "1h"), ("1h", "5m")]:
            for conf in ["close_beyond_trigger", "wick_touch_then_close_back"]:
                inter_templates.append({
                    "pattern_id": f"IP{len(inter_templates)+1:04d}",
                    "base_pattern": name, "htf_level_timeframe": htf, "ltf_trigger_timeframe": ltf,
                    "confirmation": conf,
                    "causal_detection": "HTF level from confirmed pivots on closed HTF bars only; LTF trigger on closed LTF bars; both known at decision time",
                    "status": "template_spec_not_yet_detected"})

    counts = collections.Counter()
    for s in strategies:
        for c in s["observation_classes"]:
            counts[c] += 1
        if s["general_tf_invariant"]: counts["GENERAL"] += 1
        if s["is_inter_timeframe"]: counts["INTER"] += 1
    pat_tf = collections.Counter(p["timeframe"] for p in pats["patterns"])
    combo_counts = collections.Counter(s["inter_combo"] for s in strategies if s["is_inter_timeframe"])

    out = {
        "dataset": "ADAN_Timeframe_Classification_v1",
        "rules": {
            "OBS_<TF>": "in applicable_timeframes OR general_tf_invariant (portable mono-TF logic)",
            "GENERAL": "mono-TF detector logic, portable to any timeframe (not session-clock-bound)",
            "INTER": "family MULTITIMEFRAME_SESSION or HTF/LTF/SMT/Triple-Screen logic requiring >=2 TFs simultaneously",
            "session_specific": "trigger depends on clock/session window, not portable as pure TF logic",
        },
        "counts_strategies": dict(counts),
        "inter_combos": dict(combo_counts),
        "counts_pattern_templates_by_tf": dict(pat_tf),
        "n_inter_pattern_templates": len(inter_templates),
        "strategies": strategies,
        "inter_pattern_templates": inter_templates,
    }
    (HERE / "classification_timeframes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(HERE / "strategies_by_timeframe.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id","name","family","applicable_timeframes","observation_classes","general","inter","inter_combo","session_specific"])
        for s in strategies:
            w.writerow([s["id"], s["name"], s["family"], "+".join(s["applicable_timeframes"]),
                        "+".join(s["observation_classes"]), s["general_tf_invariant"],
                        s["is_inter_timeframe"], s["inter_combo"] or "", s["session_specific"]])

    lines = ["# Index par timeframe — stratégies et patterns ADAN", "",
             "Classes : `OBS_5M/1H/4H/1D` (observable sur la temporalité), `GENERAL` (détecteur mono-TF portable),",
             "`INTER` (exige ≥2 temporalités simultanément, barre HTF close uniquement).", "",
             "## Stratégies (242) — comptes par classe", "",
             "| Classe | Nombre |", "|---|---|"]
    for k in ["OBS_5M","OBS_1H","OBS_4H","OBS_1D","GENERAL","INTER"]:
        lines.append(f"| {k} | {counts[k]} |")
    lines += ["", "## Stratégies — TF explicites du catalogue (avant portabilité GENERAL)", "",
              "| TF listée applicable | Nombre |", "|---|---|"]
    for tf in TF_ORDER:
        lines.append(f"| {tf} | {sum(tf in s['applicable_timeframes'] for s in strategies)} |")
    lines += ["", "## Stratégies INTER_TIMEFRAME (liste exhaustive)", ""]
    for s in strategies:
        if s["is_inter_timeframe"]:
            lines.append(f"- {s['id']} `{s['inter_combo']}` — {s['name']}")
    lines += ["", f"Combos inter : {dict(combo_counts)}", "",
              "## Patterns", "",
              f"- Templates mono-TF par temporalité : {dict(pat_tf)} (total {pats['n_templates']})",
              f"- Templates inter-TF (niveau HTF + déclencheur LTF) : {len(inter_templates)}",
              "- Tous les patterns nommés sont des détecteurs mono-TF donc `GENERAL` (portables), déclinés par temporalité dans les templates.",
              "", "## Observation ADAN (schéma v2, voir schema_annotation.json)",
              "- Bloc par temporalité : `chart_features_5m`, `chart_features_1h`, `chart_features_4h` (+`1d` optionnel) — même primitive causale par TF.",
              "- Bloc général : agreement/agrégats inter-TF des flags mono-TF (combinaison ligne-à-ligne au timestamp de décision).",
              "- Bloc inter : biais HTF, alignment multi-TF, confluence niveau HTF × déclencheur LTF — calculés sur barres closes uniquement.",
              ""]
    (HERE / "INDEX_BY_TIMEFRAME.md").write_text("\n".join(lines), encoding="utf-8")
    print("counts:", dict(counts))
    print("inter combos:", dict(combo_counts))
    print("pattern templates by TF:", dict(pat_tf), "| inter templates:", len(inter_templates))

if __name__ == "__main__":
    main()
