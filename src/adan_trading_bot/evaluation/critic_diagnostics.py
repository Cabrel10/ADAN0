"""Instrumentation du CRITIC (mandat §7, 17-18 nov) — évaluation OFFLINE.

Objectif : avant tout smoke/relance, mesurer si `V(s)` est **fiable**, pas
seulement si la loss baisse. Trois questions distinctes :

1. **Variance expliquée (EV)** — `V` explique-t-il mieux les retours que la
   moyenne ? EV ≤ 0 = le critic est PIRE qu'une constante (alors qu'une value
   loss peut très bien baisser : elle baisse vers la moyenne des retours).
2. **Calibration** — quand `V(s) = x`, le retour réalisé vaut-il ~x ?
   (biais, MAE, pente OLS, corrélation de Pearson ET de Spearman, accord de
   signe, bins de prédiction par quantiles).
3. **Cohérence temporelle** — les cibles sont des **retours actualisés
   réalisés** (`G_t = r_t + γ·G_{t+1}`, coupés aux frontières d'épisode),
   jamais des rewards bruts.

Le module est PUR (numpy uniquement, aucune dépendance SB3/env) : il est
testable et réutilisable tel quel par le smoke §8 et par les callbacks
d'entraînement. Aucune décision n'est prise ici : on produit des mesures.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np


def _as_float_array(x) -> np.ndarray:
    """Convertit en float64 1-D en écartant les valeurs non finies."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    return arr


def _finite_pair(y_true, y_pred):
    yt = _as_float_array(y_true)
    yp = _as_float_array(y_pred)
    if yt.size != yp.size:
        raise ValueError(
            f"tailles différentes : y_true={yt.size}, y_pred={yp.size}")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def explained_variance(y_true, y_pred) -> float:
    """EV = 1 − Var(y_true − y_pred) / Var(y_true) (convention SB3).

    - EV = 1   : prédiction parfaite ;
    - EV = 0   : aussi bon que prédire la moyenne ;
    - EV < 0   : PIRE que la moyenne (signal d'alarme critic) ;
    - variance nulle ou < 2 points → 0.0 (indéfini, jamais NaN/±inf).
    """
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size < 2:
        return 0.0
    var_t = float(np.var(yt))
    if not np.isfinite(var_t) or var_t <= 0.0:
        return 0.0
    ev = 1.0 - float(np.var(yt - yp)) / var_t
    return ev if np.isfinite(ev) else 0.0


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Rangs 1..n avec moyenne des ex-aequo (équivalent scipy rankdata)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    # moyenne des rangs pour les ex-aequo
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sums = np.zeros(counts.size, dtype=np.float64)
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return ranks


def _negligible(x: np.ndarray, rtol: float = 1e-9) -> bool:
    """Vrai si `x` est constant à la précision machine (étendue négligeable).

    Un critic non entraîné prédit une valeur ~constante (écarts 1e-14) : sans
    ce garde-fou, la pente OLS et le rang deviennent du bruit numérique
    (pente 1e13) et feraient croire à une mesure de calibration.
    """
    if x.size == 0:
        return True
    scale = max(1.0, float(np.max(np.abs(x))))
    return float(np.max(x) - np.min(x)) <= rtol * scale


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or _negligible(a) or _negligible(b):
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return r if np.isfinite(r) else 0.0


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or _negligible(a) or _negligible(b):
        return 0.0
    return _pearson(_rankdata(a), _rankdata(b))


def _ols_slope(pred: np.ndarray, real: np.ndarray) -> float:
    """Pente de real ~ pred (calibration idéale = 1.0)."""
    if pred.size < 2 or _negligible(pred):
        return 0.0
    vp = float(np.var(pred))
    if vp <= 0.0:
        return 0.0
    s = float(np.cov(pred, real, bias=True)[0, 1]) / vp
    return s if np.isfinite(s) else 0.0


def returns_to_go(rewards, values, dones, gamma: float,
                  last_bootstrap: float = 0.0) -> np.ndarray:
    """Cibles actualisées `G_t` d'une trajectoire (retour arrière).

    `G_t = r_t + γ · (0 si done_t sinon G_{t+1})` — jamais de fuite à travers
    une frontière d'épisode (un reset ne transporte pas de valeur).
    `values[t]` est la valeur PRÉDITE de l'état t (utilisée seulement pour le
    bootstrap du DERNIER pas : `last_bootstrap`, 0 par défaut = fin de
    trajectoire sans continuation connue).
    """
    r = _as_float_array(rewards)
    v = _as_float_array(values)
    d = np.asarray(dones, dtype=bool).reshape(-1)
    n = r.size
    if v.size != n or d.size != n:
        raise ValueError(
            f"tailles incohérentes : rewards={n}, values={v.size}, "
            f"dones={d.size}")
    g = float(gamma)
    out = np.zeros(n, dtype=np.float64)
    nxt = float(last_bootstrap) if np.isfinite(last_bootstrap) else 0.0
    for t in range(n - 1, -1, -1):
        rt = r[t] if np.isfinite(r[t]) else 0.0
        out[t] = rt + (0.0 if d[t] else g * nxt)
        nxt = out[t]
    return out


@dataclass
class CalibrationBin:
    index: int
    n: int
    pred_lo: float
    pred_hi: float
    pred_mean: float
    real_mean: float
    bias: float           # pred_mean − real_mean
    mae: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "index": self.index, "n": self.n,
            "pred_lo": self.pred_lo, "pred_hi": self.pred_hi,
            "pred_mean": self.pred_mean, "real_mean": self.real_mean,
            "bias": self.bias, "mae": self.mae,
        }


@dataclass
class CriticDiag:
    n: int
    critic_explained_variance: float
    mae: float
    bias: float
    slope: float
    intercept: float
    pearson: float
    spearman: float
    sign_agreement: float
    pred_mean: float
    pred_std: float
    real_mean: float
    real_std: float
    n_total: int
    n_dropped: int
    degenerate_targets: bool
    bins: List[CalibrationBin] = field(default_factory=list)

    @property
    def explained_variance(self) -> float:
        """Backward-compatible attribute; serialized output is unambiguous."""
        return self.critic_explained_variance

    def as_dict(self) -> Dict:
        return {
            "n": self.n,
            "n_total": self.n_total,
            "n_dropped": self.n_dropped,
            "degenerate_targets": self.degenerate_targets,
            "critic_explained_variance": self.critic_explained_variance,
            "mae": self.mae,
            "bias": self.bias,
            "slope": self.slope,
            "intercept": self.intercept,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "sign_agreement": self.sign_agreement,
            "pred_mean": self.pred_mean,
            "pred_std": self.pred_std,
            "real_mean": self.real_mean,
            "real_std": self.real_std,
            "bins": [b.as_dict() for b in self.bins],
        }


def calibration_report(values, returns, n_bins: int = 10) -> CriticDiag:
    """Calibration de `V(s)` contre les retours réalisés.

    - `bias` = moyenne(pred − réel) : > 0 = critic optimiste ;
    - `mae`  = erreur absolue moyenne ;
    - `slope` = pente OLS réel ~ prédit (1.0 = bien calibré ; > 1 = le critic
      sous-estime l'amplitude, < 1 = il la surestime) ;
    - `pearson` / `spearman` : ordre linéaire / rang (robuste aux queues) ;
    - `sign_agreement` : fraction des points où signe(pred) == signe(réel),
      hors zéros (un critic qui dit « gain » sur une perte est disqualifiant) ;
    - `bins` : quantiles de PRÉDICTION (effectifs ~égaux), biais par tranche —
      révèle les défauts concentrés (ex. queue haute surestimée).
    """
    yt, yp = _finite_pair(returns, values)
    n = int(yt.size)
    n_total = int(_as_float_array(returns).size)
    n_dropped = n_total - n
    if n == 0:
        return CriticDiag(
            n=0, critic_explained_variance=0.0, mae=0.0, bias=0.0,
            slope=0.0, intercept=0.0, pearson=0.0, spearman=0.0,
            sign_agreement=0.0, pred_mean=0.0, pred_std=0.0,
            real_mean=0.0, real_std=0.0, n_total=n_total,
            n_dropped=n_dropped, degenerate_targets=True, bins=[])

    diff = yp - yt
    nz = (yp != 0.0) & (yt != 0.0)
    sign_agr = (float(np.mean(np.sign(yp[nz]) == np.sign(yt[nz])))
                if np.any(nz) else 0.0)

    bins: List[CalibrationBin] = []
    nb = max(1, int(n_bins))
    # Prédiction CONSTANTE (ou variable à la précision machine) → aucun
    # découpage : sinon dix « bins » décrivent du bruit numérique et
    # laisseraient croire à une calibration mesurée.
    if n >= 2 and nb > 1 and not _negligible(yp):
        # bornes de quantiles sur la PRÉDICTION, dédupliquées (prédictions
        # constantes → un seul bin, pas de faux découpage)
        qs = np.quantile(yp, np.linspace(0.0, 1.0, nb + 1))
        qs = np.unique(qs)
        if qs.size > 2:
            idx = np.clip(np.searchsorted(qs[1:-1], yp, side="left"),
                          0, qs.size - 2)
            for b in range(qs.size - 1):
                m = idx == b
                if not np.any(m):
                    continue
                bins.append(CalibrationBin(
                    index=b, n=int(m.sum()),
                    pred_lo=float(qs[b]), pred_hi=float(qs[b + 1]),
                    pred_mean=float(np.mean(yp[m])),
                    real_mean=float(np.mean(yt[m])),
                    bias=float(np.mean(yp[m]) - np.mean(yt[m])),
                    mae=float(np.mean(np.abs(yp[m] - yt[m]))),
                ))

    slope = _ols_slope(yp, yt)
    pred_mean, real_mean = float(np.mean(yp)), float(np.mean(yt))
    return CriticDiag(
        n=n,
        critic_explained_variance=explained_variance(yt, yp),
        mae=float(np.mean(np.abs(diff))),
        bias=float(np.mean(diff)),
        slope=slope,
        intercept=real_mean - slope * pred_mean,
        pearson=_pearson(yp, yt),
        spearman=_spearman(yp, yt),
        sign_agreement=sign_agr,
        pred_mean=pred_mean,
        pred_std=float(np.std(yp)),
        real_mean=real_mean,
        real_std=float(np.std(yt)),
        n_total=n_total,
        n_dropped=n_dropped,
        degenerate_targets=bool(n < 2 or _negligible(yt)),
        bins=bins,
    )


def critic_report_from_trajectory(values, rewards, dones, gamma: float,
                                  last_bootstrap: float = 0.0,
                                  n_bins: int = 10) -> CriticDiag:
    """Rapport complet depuis une trajectoire (values ET rewards)."""
    g = returns_to_go(rewards, values, dones, gamma, last_bootstrap)
    return calibration_report(values, g, n_bins=n_bins)


def critic_reliability_verdict(report: Dict) -> Dict:
    """Applique les seuils C6 gelés; une mesure dégénérée reste indéterminée."""
    required = ("critic_explained_variance", "n", "real_std", "bias",
                "slope", "sign_agreement")
    missing = [key for key in required if key not in report]
    if missing:
        return {"status": "INCOMPLETE", "PASS": False,
                "missing": missing, "checks": {}}
    if (report.get("degenerate")
            or report.get("degenerate_targets")
            or int(report["n"]) < 2
            or float(report["real_std"]) <= 0.0):
        return {"status": "NOT_MEASURABLE", "PASS": None,
                "reason": "degenerate_targets_or_rollout", "checks": {}}
    checks = {
        "critic_explained_variance_gt_0":
            float(report["critic_explained_variance"]) > 0.0,
        "absolute_bias_lt_target_std":
            abs(float(report["bias"])) < float(report["real_std"]),
        "slope_in_0_5_to_2":
            0.5 <= float(report["slope"]) <= 2.0,
        "sign_agreement_gt_0_5":
            float(report["sign_agreement"]) > 0.5,
    }
    passed = all(checks.values())
    return {"status": "PASS" if passed else "FAIL",
            "PASS": passed, "checks": checks}
