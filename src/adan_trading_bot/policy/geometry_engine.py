"""
geometry_engine.py — canonical ATR/SL admission; full geometry NOT locked

The historical discussion below is exploratory. SL bounds are requested
constraints, TP3.5R is a baseline, and TP_MAX/fills/portfolio economics remain
unresolved. No optimality or live-trading authorization is implied.
====================================================================

Grave dans le code les conclusions ÉCONOMIQUES de la Phase 0b (commit deb24df,
dev.md §Phase 0b) — leçon apprise sur 946 633 bougies BTCUSDT :

  L'EV BRUTE du signal sweep est positive sur toute la grille testée
  (+0.065R … +0.147R), mais l'EV NETTE n'émerge que si les frais ramenés
  en unités de risque restent absorbables :

      frais_R = frais_RT / sl_distance_pct

  · SL « micro-mèche » ~0.15 % → frais_R ≈ 2.67 R  → trade mort d'avance
  · SL structurel 1.2 %      → frais_R ≈ 0.33 R (taker) / 0.07 R (maker)

  D'où les invariants NON NÉGOCIABLES gravés ici :
    1. SL_distance = max(1.2 %, 1.0 × ATR_1h %)   — plancher structurel,
       interdiction formelle du micro-SL qui gonfle les frais en R.
    2. TP = 3.5 × SL_distance                     — expansion du contenant 4h.
    3. Frais_R ≤ 0.30 R                           — refus géométrique sinon.
    4. EV nette = P(win)·TP_R − (1−P(win))·1 − frais_R  > 0 exigé.

L'IA ne choisit jamais une sortie arbitraire : le stop est une INVALIDATION
structurelle (mèche/ATR/niveau), la cible une EXPANSION du contenant.

Référence : workflow étape 7 + dev.md §Phase 0b (conséquences gravées).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityError

# Requested SL constraints, measured on TRAIN; not permanently optimal geometry.
SL_FLOOR_PCT = 0.012          # plancher structurel : 1.2 %
SL_ATR_MULT = 1.0             # alternative : 1.0 × ATR (du contenant 1h)
SL_MIN_BOUND = 0.012          # SL_MIN = max(1.20%, 1.0 × ATR_1h)
SL_MAX_BOUND = 0.030          # SL_MAX = min(3.00%, 2.5 × ATR_1h)
SL_ATR_MAX_MULT = 2.5
TP_R_RATIO = 3.5              # exploratory Phase0b baseline, not an optimality claim
TP_MIN_R = 3.5                # baseline (live selection remains 3.5R-only)
# Frozen research grid. 1.5R/2.5R are NEVER admitted to live plan selection
# (select_best_plan still requires TP_MIN_R); they exist so the dataset can
# measure the TP<->hit-rate tradeoff instead of assuming 3.5R is achievable.
TP_GRID_R = (1.5, 2.5, 3.5)
TP_BASELINE_STATUS = "BASELINE_ONLY_TP_MAX_UNRESOLVED"
TP_RESEARCH_STATUS = "FROZEN_RESEARCH_TP_GRID_1.5_2.5_3.5"

# Research envelope (scan_tppct_v1): TP expressed in PRICE percent, R is DERIVED
# from the SL (tp_r = tp_pct / sl_pct), so the SL becomes the degree of freedom.
# Anything outside the frozen pct grid is rejected, never invented. A derived R
# multiple is only admissible inside a sane band: below 0.5R the target sits
# inside the noise floor of a 5-minute bar; above 6.0R the price envelope
# (<= ~30% at SL_MAX 5%) leaves the SPOT envelope the account contract allows.
TP_PCT_GRID = (0.010, 0.015, 0.020, 0.025, 0.030)
TP_R_DERIVED_MIN = 0.5
TP_R_DERIVED_MAX = 6.0
TP_R_DERIVED_LIMITS = (TP_R_DERIVED_MIN, TP_R_DERIVED_MAX)
TP_PCT_STATUS = "FROZEN_RESEARCH_PRICE_TP_GRID_1.0-3.0"


def tp_status_for(tp_r: float) -> str:
    return TP_BASELINE_STATUS if tp_r == TP_MIN_R else TP_RESEARCH_STATUS
from adan_trading_bot.policy.market_contract import FEES_R_MAX, load_market_contract, MarketContractError
FEES_RT_TAKER = 0.0040        # 0.40 % aller-retour (stress-test)
FEES_RT_MAKER = 0.0008        # 0.08 % aller-retour (ordres limit post-only)


@dataclass(frozen=True)
class PlanCandidate:
    """Spécification d'un plan de trading candidat."""
    direction: str                     # LONG entry only under SPOT
    sl_pct: float                      # ex: 0.012 (1.2%)
    tp_r: float                        # ex: 3.5 (3.5R)
    horizon: int = 288                 # 288 barres 5m = 24h
    execution_mode: str = "MAKER_POST_ONLY"
    portfolio_state: Optional[object] = None
    atr_observation: Optional[object] = None
    sl_min_bound: Optional[float] = None
    sl_max_bound: Optional[float] = None
    tp_status: str = TP_BASELINE_STATUS
    market: str = "SPOT"
    tp_spec: str = "R_MULTIPLE"        # 'R_MULTIPLE' (canon) | 'PRICE_PCT' (derivedResearch)
    tp_pct: Optional[float] = None     # TP in price fraction when tp_spec == 'PRICE_PCT'

    def admissible(self, market_contract=None):
        market = market_contract or load_market_contract()
        ok = (self.market == market.market and self.direction in market.entry_directions and self.horizon > 0
              and self.atr_observation is not None and self.atr_observation.available
              and self.sl_min_bound is not None and self.sl_max_bound is not None
              and math.isfinite(self.sl_pct) and math.isfinite(self.tp_r)
              and self.sl_min_bound <= self.sl_pct <= self.sl_max_bound)
        if not ok:
            return False
        # The canonical R-multiple gate is UNCHANGED for tp_spec == 'R_MULTIPLE'
        # (live plan selection and old datasets keep their frozen grid). The
        # price-pct research envelope derives tp_r = tp_pct / sl_pct with BOTH
        # gates frozen: the tp_pct must belong to the declared grid AND the
        # derived multiple must live in the sane band, else the plan is rejected.
        if self.tp_spec == "PRICE_PCT":
            return (self.tp_pct is not None and self.tp_pct in TP_PCT_GRID
                    and TP_R_DERIVED_LIMITS[0] <= self.tp_r <= TP_R_DERIVED_LIMITS[1]
                    and math.isclose(self.tp_r, self.tp_pct / self.sl_pct, rel_tol=1e-9))
        return self.tp_r in TP_GRID_R


@dataclass(frozen=True)
class TradeGeometry:
    """Géométrie validée d'un trade candidat (ou rejet motivé)."""
    viable: bool
    direction: str              # 'LONG' | 'SHORT' | 'NONE'
    entry: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    sl_distance_pct: float = 0.0
    tp_distance_pct: float = 0.0
    risk_r: float = 1.0
    frais_r: float = 0.0
    ev_brute_r: float = 0.0
    ev_nette_r: float = 0.0
    motif_refus: str = ""
    candidate_plan: Optional[PlanCandidate] = None
    ev_source: str = "BINARY_TP_SL_PROXY_NOT_PREDICTED_NET_RETURN"


def _atr_pct_from_snapshot(snap, availability_contract=None) -> float:
    """Canonical fraction only, admitted by feature contract; never a proxy."""
    if availability_contract is None:
        raise FeatureAvailabilityError("Canonical ATR requires feature availability contract")
    values = availability_contract.materialize(snap, ["c1h.atr_1h", "c1h.atr_1h_pct"])
    return values["c1h.atr_1h_pct"]


def compute_geometry(
    direction: str,
    entry: float,
    invalidation_level: float,
    atr_1h_pct: Optional[float] = None,
    p_tp_first: float = 0.55,
    fees_rt: Optional[float] = None,
    *, snapshot=None, availability_contract=None,
) -> TradeGeometry:
    """Construit et valide la géométrie d'un trade candidat.

    direction          : 'LONG' ou 'SHORT'
    entry              : prix d'entrée (open de la 5m suivante, typiquement)
    invalidation_level : niveau structurel d'invalidation (mèche/niveau) —
                         le SL technique, AVANT application du plancher.
    atr_1h_pct         : optional fraction cross-check, NEVER the authoritative source;
                         snapshot + availability_contract are mandatory
    p_tp_first              : P(TP_FIRST), NEVER P(Y_WIN). Binary TP/SL economics are a legacy proxy;
                         timeouts/gap losses require plan-conditioned NET_RETURN for production
    fees_rt            : expected round-trip costs from central SPOT contract by default

    Retourne un TradeGeometry — viable=False avec motif si un invariant tombe.
    """
    from adan_trading_bot.policy.market_contract import load_market_contract, MarketContractError
    if fees_rt is None:
        fees_rt = load_market_contract().cost_rt      # configured spot per-side costs x2
    try:
        load_market_contract().require_direction(direction)
    except MarketContractError as error:
        return TradeGeometry(False, "NONE", motif_refus=f"direction invalide: {error}")
    if entry <= 0:
        return TradeGeometry(False, "NONE", motif_refus="entry invalide")

    try:
        fraction = _atr_pct_from_snapshot(snapshot, availability_contract)
        floor_pct, ceiling_pct = compute_sl_bounds(fraction)
        floor_pct = max(floor_pct, fees_rt / FEES_R_MAX)
    except (FeatureAvailabilityError, ValueError, AttributeError) as error:
        return TradeGeometry(False, "NONE", motif_refus=f"ATR unavailable: {error}")
    if atr_1h_pct is not None and not math.isclose(atr_1h_pct, fraction, rel_tol=1e-12, abs_tol=1e-12):
        return TradeGeometry(False, "NONE", motif_refus="ATR scalar differs from canonical snapshot fraction")
    if not math.isfinite(entry) or not math.isfinite(invalidation_level) or not (0 <= p_tp_first <= 1) or not math.isfinite(fees_rt) or fees_rt < 0:
        return TradeGeometry(False, "NONE", motif_refus="invalid economics or price")
    if floor_pct > ceiling_pct:
        return TradeGeometry(False, "NONE", motif_refus="SL_MIN > SL_MAX")
    structural_pct = abs(entry - invalidation_level) / entry if invalidation_level > 0 else 0.0
    sl_pct = max(structural_pct, floor_pct)
    if sl_pct > ceiling_pct:
        return TradeGeometry(False, "NONE", motif_refus="structural SL above canonical SL_MAX")

    # ── Invariant 2 : cible = expansion du contenant (3.5 R) ─────────────────
    tp_pct = TP_R_RATIO * sl_pct

    if direction == "SHORT":
        stop = entry * (1 + sl_pct)
        target = entry * (1 - tp_pct)
    else:
        stop = entry * (1 - sl_pct)
        target = entry * (1 + tp_pct)

    # ── Invariant 3 : viabilité économique (leçon Phase 0b) ──────────────────
    frais_r = fees_rt / sl_pct
    if frais_r > FEES_R_MAX:
        return TradeGeometry(
            False, "NONE", entry=entry, sl_distance_pct=sl_pct,
            frais_r=frais_r,
            motif_refus=(f"géométrie non viable : frais {frais_r:.2f}R > "
                         f"{FEES_R_MAX}R (SL {sl_pct*100:.2f}% trop serré)"),
        )

    # ── Invariant 4 : EV nette positive exigée ───────────────────────────────
    ev_brute = p_tp_first * TP_R_RATIO - (1.0 - p_tp_first) * 1.0
    ev_nette = ev_brute - frais_r
    if ev_nette <= 0:
        return TradeGeometry(
            False, "NONE", entry=entry, sl_distance_pct=sl_pct,
            tp_distance_pct=tp_pct, frais_r=frais_r,
            ev_brute_r=ev_brute, ev_nette_r=ev_nette,
            motif_refus=f"EV nette {ev_nette:+.3f}R ≤ 0 (P(win)={p_tp_first:.2f})",
        )

    return TradeGeometry(
        True, direction, entry=entry, stop_loss=stop, take_profit=target,
        sl_distance_pct=sl_pct, tp_distance_pct=tp_pct, risk_r=1.0,
        frais_r=frais_r, ev_brute_r=ev_brute, ev_nette_r=ev_nette,
        candidate_plan=PlanCandidate(direction, sl_pct, TP_MIN_R,
                                     atr_observation=snapshot.atr_1h,
                                     sl_min_bound=floor_pct, sl_max_bound=ceiling_pct,
                                     portfolio_state=snapshot.portfolio.copy()),
    )


def compute_sl_bounds(atr_1h_pct: float, *, extended_sl_grid: bool = False) -> Tuple[float, float]:
    """
    Calcule les bornes d'admissibilité du Stop Loss (ORDRE 4A) :
      SL_MIN = max(1.20%, 1.0 × ATR_1h)
      SL_MAX = min(3.00%, 2.5 × ATR_1h)   [standard]
      Variante Phase D/S (extended_sl_grid=True) : SL_MAX = min(5.00%, 12.0 × ATR_1h)
      pour explorer les stops 4 % et 5 % compatibles avec la règle du compte (4% risque x 80% alloc).
    """
    if not math.isfinite(atr_1h_pct) or atr_1h_pct < 0:
        raise ValueError("ATR must be an available finite fraction, not percent-points")
    sl_min = max(SL_MIN_BOUND, SL_ATR_MULT * atr_1h_pct)
    max_bound = 0.050 if extended_sl_grid else SL_MAX_BOUND
    atr_max_mult = 12.0 if extended_sl_grid else SL_ATR_MAX_MULT
    sl_max = min(max_bound, atr_max_mult * atr_1h_pct)
    return sl_min, sl_max


def generate_candidate_grid(snapshot, direction: str, *, availability_contract,
                            horizon: int = 288, market_contract=None,
                            extended_sl_grid: bool = False,
                            tp_grid: Tuple[float, ...] = (TP_MIN_R,),
                            tp_pct_grid: Optional[Tuple[float, ...]] = None) -> List[PlanCandidate]:
    """Provenance-bearing SL/TP candidates.

    Two mutually exclusive frozen generation modes (never both):
      - R_MULTIPLE (default/canon): tp_grid subset of {1.5, 2.5, 3.5} R.
      - PRICE_PCT (research envelope scan_tppct_v1): tp_pct_grid subset of
        {1.0, 1.5, 2.0, 2.5, 3.0} % of entry price; tp_r DERIVED per-SL as
        tp_pct / sl_pct, kept only within a sane R band. The SL therefore
        becomes the actual degree of freedom, exactly the research question.
    Anything outside the frozen grids is rejected, never invented.
    """
    from adan_trading_bot.policy.market_contract import load_market_contract
    market = market_contract or load_market_contract()
    market.require_direction(direction)          # SHORT under SPOT raises, never silently dropped
    if horizon <= 0:
        return []
    if tp_pct_grid is not None:
        if tp_grid not in (None, (TP_MIN_R,)):
            raise ValueError("tp_grid and tp_pct_grid are mutually exclusive generation modes")
        if (not tp_pct_grid or len(set(tp_pct_grid)) != len(tp_pct_grid)
                or any(p not in TP_PCT_GRID for p in tp_pct_grid)):
            raise ValueError(f"TP pct grid must be a unique subset of frozen {TP_PCT_GRID}")
        tp_pcts = sorted(tp_pct_grid)
    else:
        if (not tp_grid or len(set(tp_grid)) != len(tp_grid)
                or any(tp not in TP_GRID_R for tp in tp_grid)):
            raise ValueError(f"TP grid must be a unique subset of frozen {TP_GRID_R}")
        tp_pcts = None
    try:
        fraction = _atr_pct_from_snapshot(snapshot, availability_contract)
        sl_min, sl_max = compute_sl_bounds(fraction, extended_sl_grid=extended_sl_grid)
    except (FeatureAvailabilityError, ValueError, AttributeError):
        return []
    # Cost feasibility: round-trip costs must stay <= FEES_R_MAX in R units.
    sl_min = max(sl_min, market.min_sl_for_costs)
    if sl_min > sl_max:
        return []
    grid_points = (0.012, 0.015, 0.018, 0.020, 0.025, 0.030, 0.040, 0.050) if extended_sl_grid else (0.012, 0.015, 0.018, 0.020, 0.025, 0.030)
    sls = sorted(set([sl_min, sl_max] + [s for s in grid_points
                                     if sl_min <= s <= sl_max]))
    if tp_pcts is not None:
        # PRICE_PCT mode: fixed TP in price, derived R per SL; R band applied
        # BEFORE candidate creation (absurd geometry is rejected, never relayed).
        candidates = []
        for tp_p in tp_pcts:
            for sl in sls:
                derived_r = tp_p / sl
                if not (TP_R_DERIVED_LIMITS[0] <= derived_r <= TP_R_DERIVED_LIMITS[1]):
                    continue
                candidates.append(PlanCandidate(direction, sl, derived_r, horizon=horizon, market=market.market,
                                                portfolio_state=snapshot.portfolio.copy(),
                                                atr_observation=snapshot.atr_1h,
                                                sl_min_bound=sl_min, sl_max_bound=sl_max,
                                                tp_status=TP_PCT_STATUS,
                                                tp_spec="PRICE_PCT", tp_pct=tp_p))
        if not all(plan.admissible(market) for plan in candidates):
            raise ValueError("Generated inadmissible candidate")
        return candidates
    plans = [PlanCandidate(direction, sl, tp, horizon=horizon, market=market.market,
                           portfolio_state=snapshot.portfolio.copy(),
                           atr_observation=snapshot.atr_1h,
                           sl_min_bound=sl_min, sl_max_bound=sl_max,
                           tp_status=tp_status_for(tp))
             for tp in sorted(tp_grid) for sl in sls]
    if not all(plan.admissible(market) for plan in plans):
        raise ValueError("Generated inadmissible candidate")
    return plans


def select_best_plan(
    snapshot,
    candidate_evaluations: List[Tuple[PlanCandidate, float]], # List of (plan, p_tp_first)
    fees_rt: Optional[float] = None,
    *, availability_contract=None,
) -> Tuple[Optional[PlanCandidate], Optional[TradeGeometry]]:
    """
    Sélectionne le meilleur plan admissible (ORDRE 4B) :
      - Rejette si frais_R > 0.30 R
      - Rejette si EV_nette ≤ 0
      - Recherche le plan maximisant la probabilité de succès P(TP avant SL)
        sous contrainte d'EV nette positive.
    """
    best_plan = None
    best_geom = None
    best_ev = float("-inf")
    entry = snapshot.price
    if fees_rt is None:
        from adan_trading_bot.policy.market_contract import load_market_contract
        fees_rt = load_market_contract().cost_rt
    try:
        fraction = _atr_pct_from_snapshot(snapshot, availability_contract)
        sl_min, sl_max = compute_sl_bounds(fraction)
        sl_min = max(sl_min, fees_rt / FEES_R_MAX)
    except (FeatureAvailabilityError, ValueError, AttributeError):
        return None, None
    if sl_min > sl_max or not math.isfinite(fees_rt) or fees_rt < 0:
        return None, None

    market = load_market_contract()
    for plan, p_tp_first in candidate_evaluations:
        market.require_direction(plan.direction)
        if (not plan.admissible(market) or not sl_min <= plan.sl_pct <= sl_max
                or plan.sl_min_bound != sl_min or plan.sl_max_bound != sl_max
                or plan.atr_observation != snapshot.atr_1h
                or not math.isfinite(p_tp_first) or not 0 <= p_tp_first <= 1
                or plan.tp_r != TP_MIN_R or plan.tp_status != "BASELINE_ONLY_TP_MAX_UNRESOLVED"):
            continue
        frais_r = fees_rt / plan.sl_pct
        if frais_r > FEES_R_MAX:
            continue

        ev_brute = p_tp_first * plan.tp_r - (1.0 - p_tp_first) * 1.0
        ev_nette = ev_brute - frais_r
        if ev_nette <= 0:
            continue

        # Calcul des prix cibles
        if plan.direction == "SHORT":
            stop = entry * (1.0 + plan.sl_pct)
            target = entry * (1.0 - plan.tp_r * plan.sl_pct)
        else:
            stop = entry * (1.0 - plan.sl_pct)
            target = entry * (1.0 + plan.tp_r * plan.sl_pct)

        geom = TradeGeometry(
            viable=True,
            direction=plan.direction,
            entry=entry,
            stop_loss=stop,
            take_profit=target,
            sl_distance_pct=plan.sl_pct,
            tp_distance_pct=plan.tp_r * plan.sl_pct,
            risk_r=1.0,
            frais_r=frais_r,
            ev_brute_r=ev_brute,
            ev_nette_r=ev_nette,
            candidate_plan=plan
        )

        if ev_nette > best_ev:
            best_ev = ev_nette
            best_plan = plan
            best_geom = geom

    return best_plan, best_geom
