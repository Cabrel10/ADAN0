#!/usr/bin/env python
"""Build the durable VAL v3 report; never issue a verdict before 5/5 chunks."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WORKTREE = Path(os.environ.get(
    "ADAN_WORKTREE",
    "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"))
sys.path.insert(0, str(WORKTREE / "src"))
from adan_trading_bot.evaluation.preflight_checks import (  # noqa: E402
    check_chunk_coverage,
    check_selectivity_qualification,
)

RULES = ("R0_all_admissible", "R1_ptp_q4", "R2_ptp_p90",
         "R3_nrp_q75", "R4_ptp_q4_mae_ok", "R5_pwin_q75")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_report(data: dict) -> str:
    chunks = data.get("chunks", {})
    ids = sorted(int(k) for k in chunks)
    complete = ids == list(range(5))
    lines = [
        "# Sweep VAL v3 — rapport incrémental",
        "",
        f"Chunks terminés : **{len(ids)}/5** (`{', '.join(map(str, ids)) or 'aucun'}`).",
        "",
        ("Verdict global : **EN ATTENTE** — aucun verdict avant 5/5."
         if not complete else "Verdict global : **5/5 atteint** — voir contrôles C9/C10 ci-dessous."),
        "",
        "Seuils TRAIN gelés : ptp_q4=0.631989, ptp_p90=0.635697, "
        "nrp_q75=-0.056286, pwin_q75=0.613693, mae_median=0.640364.",
        "",
        "## Couverture par chunk",
        "",
        "| chunk | attendu | visité unique | couverture | doublons | trous 5m | première | dernière |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    coverage_rows = []
    for k in ids:
        chunk = chunks[str(k)]
        cov = chunk["coverage"]
        coverage_rows.append(cov)
        lines.append(
            f"| {k} | {cov['expected_bars']} | {cov['visited_bars']} | "
            f"{_fmt(cov['coverage_frac'] * 100, 2)}% | {cov['duplicate_visits']} | "
            f"{cov['holes_5m']} | {cov['first_ts']} | {cov['last_ts']} |")
    c9 = (check_chunk_coverage(coverage_rows) if complete else None)
    if complete:
        lines.extend(["", f"C9 couverture : **{'PASS' if c9['PASS'] else 'FAIL'}** "
                      f"(chevauchements={len(c9['overlaps'])}, "
                      f"chunks manquants={len(c9['missing_chunks'])}, "
                      f"couverture insuffisante={len(c9['low_coverage'])}, "
                      f"mesures invalides={len(c9['invalid'])})."])

    lines.extend([
        "",
        "## Résultats par règle et chunk",
        "",
        "| chunk | règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | slippage | sorties TP/SL/EXIT/48h | max DD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ])
    for k in ids:
        chunk = chunks[str(k)]
        for rule_name in RULES:
            row = chunk["rules"][rule_name]
            wr = None if row["winrate"] is None else row["winrate"] * 100
            tp_before_sl = (None if row["p_tp_before_sl"] is None
                            else row["p_tp_before_sl"] * 100)
            lines.append(
                f"| {k} | {rule_name} | {row['plans_seen']} | "
                f"{row['plans_admissible']} | {row['enter_requests']} | "
                f"{row['opens']} | {row['trades']} | "
                f"{_fmt(wr, 1)}% | "
                f"{_fmt(tp_before_sl, 1)}% | "
                f"{_fmt(row['ev_net_per_trade'])} | {_fmt(row['fees_usd'])} | "
                f"{row['slippage_bps_per_fill']} bps/fill (embedded) | "
                f"{row['exits']['TP']}/{row['exits']['SL']}/"
                f"{row['exits']['EXIT']}/{row['exits']['48h']} | "
                f"{_fmt(row['max_drawdown'] * 100, 2)}% |")

    if complete:
        lines.extend(["", "## C10 — qualification gelée", ""])
        lines.extend([
            "| règle | trades | EV nette/trade ($) | EV 2022 | EV 2023 | qualifiée |",
            "|---|---:|---:|---:|---:|---|",
        ])
        qualified_rules = []
        for rule_name in RULES:
            trades = [
                trade for k in ids
                for trade in chunks[str(k)]["rules"][rule_name]["trade_records"]
            ]
            pnl = [float(t["pnl_net_usd"]) for t in trades]
            by_year = {
                year: [float(t["pnl_net_usd"]) for t in trades
                       if int(t["year"]) == year]
                for year in (2022, 2023)
            }
            ev = sum(pnl) / len(pnl) if pnl else 0.0
            ev22 = sum(by_year[2022]) / len(by_year[2022]) if by_year[2022] else 0.0
            ev23 = sum(by_year[2023]) / len(by_year[2023]) if by_year[2023] else 0.0
            verdict = check_selectivity_qualification({
                "ev_net": ev, "trades": len(pnl),
                "ev_2022": ev22, "ev_2023": ev23,
            })
            if verdict["PASS"]:
                qualified_rules.append(rule_name)
            lines.append(
                f"| {rule_name} | {len(pnl)} | {_fmt(ev)} | {_fmt(ev22)} | "
                f"{_fmt(ev23)} | {'PASS' if verdict['PASS'] else 'FAIL'} |")
        lines.extend([
            "",
            "Une règle ne peut être activée que si EV nette > 0,004, "
            "au moins 100 clôtures, et EV positive sur VAL 2022 et 2023. "
            "Sinon le mécanisme de sélection/KL reste dormant.",
            "",
            ("Règles qualifiées C10 : **" + ", ".join(qualified_rules) + "**."
             if qualified_rules else
             "Décision C10 : **aucune règle qualifiée**, KL dormant."),
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(data.get("chunks"), dict):
        raise ValueError("aggregate JSON must contain a chunks object")
    report = build_report(data)
    _atomic_write(args.output, report)
    print(f"REPORT {len(data['chunks'])}/5 -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
