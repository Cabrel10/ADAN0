"""Décision patron 18 nov : croissance géométrique en ÉVALUATION OFFLINE.

Kelly n'entre PAS dans le sizing (contrat de sizing par paliers conservé).
La croissance composée est une MÉTRIQUE d'évaluation : log-croissance,
drawdown du capital « shadow », temps en marché — calculée hors reward.
La reward PPO reste `mtm_pure` (Δequity nette exacte).

Point critique ADAN : les RESETS économiques (kill-switch /
economic_reset) restaurent artificiellement l'équité initiale. Cette
restauration n'est PAS une création de richesse. Le shadow equity ne
récupère donc JAMAIS le capital liquidé :

    S_0 = E_0
    pas ordinaire t :   S_t = S_{t-1} * (E_t / E_{t-1})
    pas de KILL t :     S_t = S_{t-1} * (R_t / E_{t-1})     (R = equity
                        RÉELLE mesurée avant economic_reset)
    rebase post-kill :  facteur 1 (le nouveau départ à E_init ne compte pas)

    log_croissance_total = Σ ln(facteur) = ln(S_final / S_0)

API pure (aucune dépendance env/SB3) → testable et utilisable sur
n'importe quelle trajectoire exportée (step, equity, kind).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import math

KILL = "kill"
RESET = "reset"


@dataclass
class GrowthResult:
    """Métriques de croissance composée d'une trajectoire."""

    n_steps: int
    shadow_initial: float
    shadow_final: float
    log_growth_total: float
    log_growth_per_step: float
    geometric_mean_per_step: float
    total_return: float
    max_drawdown: float
    time_in_market: float
    n_kills: int
    n_resets: int
    kill_equities: List[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_steps": self.n_steps,
            "shadow_initial": self.shadow_initial,
            "shadow_final": self.shadow_final,
            "log_growth_total": self.log_growth_total,
            "log_growth_per_step": self.log_growth_per_step,
            "geometric_mean_per_step": self.geometric_mean_per_step,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "time_in_market": self.time_in_market,
            "n_kills": self.n_kills,
            "n_resets": self.n_resets,
            "kill_equities": self.kill_equities,
        }


def growth_metrics(
    path: Sequence[Tuple[float, str, bool]],
    eps: float = 1e-12,
) -> GrowthResult:
    """Calcule la croissance composée d'une trajectoire, resets exclus.

    Args:
        path: séquence de tuples ``(equity, kind, in_market)`` dans l'ordre
            chronologique. ``equity`` = équité MTM observée au pas.
            ``kind`` ∈ {"step", "kill", "reset"} :
              * "step"  : pas ordinaire ;
              * "kill"  : pas terminal kill-switch — ``equity`` DOIT être
                l'équité RÉELLE mesurée AVANT economic_reset ;
              * "reset" : premier pas de la nouvelle vie après restauration
                (facteur 1, aucune création de richesse).
            ``in_market`` : position ouverte pendant le pas (temps en marché).
        eps: plancher numérique (évite log(0) ; une équité ≤ eps est une
            ruine effective — log → très négatif, jamais +inf).

    Returns:
        GrowthResult. Si aucune transition n'est exploitable, les champs de
        croissance valent 0.0 et ``n_steps`` reflète la longueur du chemin.
    """
    if not path:
        raise ValueError("trajectoire vide")

    first_eq = float(path[0][0])
    shadow = first_eq if math.isfinite(first_eq) and first_eq > eps else eps
    prev_eq = shadow
    logs: List[float] = []
    peak = shadow
    max_dd = 0.0
    n_kills = 0
    n_resets = 0
    n_steps_real = 0
    kill_equities: List[float] = []
    in_mkt_steps = 0

    for i, (equity, kind, in_market) in enumerate(path):
        eq = float(equity)
        kind = str(kind or "step").lower()
        if bool(in_market):
            in_mkt_steps += 1

        # Le premier point est la BASE : aucune transition, aucun rendement.
        if i == 0:
            if kind == RESET:
                n_resets += 1
            elif kind == KILL:
                # Métadonnée conservée (traçabilité) mais pas de transition.
                n_kills += 1
                kill_equities.append(eq)
            if math.isfinite(eq) and eq > eps:
                prev_eq = eq
            continue

        if kind == RESET:
            # Nouvelle vie : le capital restauré ne crée AUCUNE richesse.
            # Facteur 1 explicite (traçable), hors moyenne par pas.
            n_resets += 1
            logs.append(0.0)
            prev_eq = eq if math.isfinite(eq) and eq > eps else eps
            continue

        if not math.isfinite(eq):
            # Donnée inexploitable : on ne fabrique ni gain ni perte.
            prev_eq = prev_eq if prev_eq > eps else eps
            logs.append(0.0)
            continue

        if kind == KILL:
            n_kills += 1
            kill_equities.append(eq)
        # Perte (ou gain) RÉELLE jusqu'à l'équité mesurée.
        denom = prev_eq if prev_eq > eps else eps
        factor = max(eq, eps) / denom
        logs.append(math.log(factor))
        shadow *= factor
        n_steps_real += 1
        prev_eq = eq if eq > eps else eps

        if shadow > peak:
            peak = shadow
        if peak > 0:
            dd = (peak - shadow) / peak
            if dd > max_dd:
                max_dd = dd

    log_total = float(sum(logs)) if logs else 0.0
    log_per = log_total / n_steps_real if n_steps_real else 0.0
    return GrowthResult(
        n_steps=len(path),
        shadow_initial=first_eq,
        shadow_final=shadow,
        log_growth_total=log_total,
        log_growth_per_step=log_per,
        geometric_mean_per_step=(math.expm1(log_per) if n_steps_real else 0.0),
        total_return=(shadow / first_eq - 1.0) if first_eq > eps else 0.0,
        max_drawdown=float(max_dd),
        time_in_market=(in_mkt_steps / len(path)) if path else 0.0,
        n_kills=n_kills,
        n_resets=n_resets,
        kill_equities=kill_equities,
    )


def trajectory_from_trace(
    trace: Iterable[dict],
) -> List[Tuple[float, str, bool]]:
    """Convertit une trace d'env en chemin ``(equity, kind, in_market)``.

    Trace attendue (champs optionnels, ordre chronologique garanti par
    l'env) : ``{"equity": float, "kill": bool, "reset": bool,
    "in_market": bool}``. ``kill=True`` → kind="kill" (equity DOIT être
    l'équité réelle pré-reset, l'env l'enregistre ainsi).
    """
    out: List[Tuple[float, str, bool]] = []
    for rec in trace:
        if not isinstance(rec, dict):
            continue
        kind = "reset" if rec.get("reset") else ("kill" if rec.get("kill") else "step")
        try:
            eq = float(rec.get("equity", 0.0))
        except (TypeError, ValueError):
            continue
        out.append((eq, kind, bool(rec.get("in_market", False))))
    return out
