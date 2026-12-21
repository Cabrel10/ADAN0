"""
nested_state_builder.py — ADAN-System-One · Étape 1 (État temporel)
====================================================================

Principe cardinal du workflow : **la clôture 5m est l'horloge maîtresse
unique**. Les contenants 1h et 4h ne sont jamais des bougies figées chargées
depuis un autre fichier — ce sont des **contenants vivants en cours de
formation**, reconstruits depuis la séquence 5m et tronqués à la seconde
exacte de clôture de la 5m observée.

    1 contenant 1h  = 12 × 5m   (phase k = minute//5 + 1,  k ∈ 1..12)
    1 contenant 4h  = 48 × 5m   (phase m = (heure%4)*12 + k, m ∈ 1..48)

Conséquence structurelle : le tenseur d'état est **totalement causal** —
il est impossible qu'il contienne une fuite de données futures.

Pourquoi ce module remplace le MTF statique (erreur documentée) :
  L'ancien ADAN injectait les bougies 1h/4h DÉJÀ FERMÉES (latence déguisée
  en confluence). Ici, à k=7/12 par exemple, le contenant 1h n'est qu'à
  58 % de sa formation : son high/low/range sont RUNNING, pas définitifs.

Référence : dev.md §ADAN-SYSTEM-ONE, workflow étape 1 + LivingStateSnapshot.
Validé par Phase 0b (edge des contenants confirmé POSITIF sur test).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from adan_trading_bot.data.canonical_atr import canonical_atr_1h, ATR1hObservation


# ─── Dimensions canoniques ────────────────────────────────────────────────────
BARS_PER_1H = 12      # 12 × 5m
BARS_PER_4H = 48      # 48 × 5m
LOOKBACK_SEQ = 36     # fenêtre de la séquence 5m (features micro)
N_FEATURES_5M = 8     # [O, H, L, C, V, mèche_haute, mèche_basse, corps]


def candle_shape(o: float, h: float, l: float, c: float, atr: float) -> Optional[dict]:
    """Calcule la géométrie normalisée d'une bougie (5m, 1h ou 4h).
    
    Retourne None si données indisponibles ou dégénérées. Jamais de substitution par 0.
    """
    rng = h - l
    if not np.isfinite([o, h, l, c, atr]).all() or rng <= 1e-9 * c or atr <= 0:
        return None  # indisponible, jamais 0
    return {
        "body_signed": float((c - o) / rng),
        "upper_wick": float((h - max(o, c)) / rng),
        "lower_wick": float((min(o, c) - l) / rng),
        "close_pos": float((c - l) / rng),
        "range_atr": float(rng / atr),
    }


def slope_atr(closes: np.ndarray, atr: float) -> Optional[float]:
    """Pente linéaire des clôtures fermées normalisée par l'ATR."""
    if len(closes) < 2 or not np.isfinite(closes).all() or atr <= 0:
        return None
    y = np.asarray(closes, float)
    x = np.arange(len(y))
    slope = float(np.polyfit(x, y, 1)[0])
    return float(slope / atr)


def range_ctx(price: float, hi: float, lo: float, atr: float) -> Optional[dict]:
    """Position du prix courant par rapport au range du contenant 4h précédent fermé."""
    rng = hi - lo
    if not np.isfinite([price, hi, lo, atr]).all() or rng <= 1e-9 * price or atr <= 0:
        return None
    return {
        "pos": float((price - lo) / rng),
        "dist_hi_atr": float((hi - price) / atr),
        "dist_lo_atr": float((price - lo) / atr),
    }


@dataclass(frozen=True)
class LivingStateSnapshot:
    """Tenseur d'état vivant S_t — extrait à la clôture de la 5m d'indice t.

    Garantie causale : seules les barres d'indice ≤ t sont utilisées.
    """

    timestamp: pd.Timestamp
    price: float

    # 1. Précision : la 5m qui vient de fermer + sa séquence récente
    bar_5m: np.ndarray          # shape (8,) — [O, H, L, C, V, wick_up, wick_dn, body]
    seq_5m: np.ndarray          # shape (LOOKBACK_SEQ, 8)

    # 2. Perception : contenant 1h EN COURS de formation
    phase_1h: float             # k / 12  (0.083 … 1.0)
    running_1h: np.ndarray      # [open_1h, running_high, running_low, running_vol]
    pos_in_1h: float            # (close_5m − running_low) / running_range  ∈ [0,1]
    sweep_high_1h: int          # 1 si high_5m > high_1h_précédent ET close réintègre
    sweep_low_1h: int           # 1 si low_5m < low_1h_précédent ET close réintègre
    prev_1h: np.ndarray         # [open, high, low, close, volume] du contenant 1h FERMÉ précédent

    # 3. Horizon : contenant 4h EN COURS de formation
    phase_4h: float             # m / 48  (0.021 … 1.0)
    running_4h: np.ndarray      # [open_4h, running_high, running_low, running_vol]
    pos_in_4h: float            # position dans le range 4h courant ∈ [0,1]
    sweep_high_4h: int          # balayage de l'extrême haut de la 4h précédente
    sweep_low_4h: int           # balayage de l'extrême bas de la 4h précédente
    prev_4h: np.ndarray         # [open, high, low, close, volume] du contenant 4h FERMÉ précédent

    # 4. Proprioception : état du trader (injecté par l'appelant)
    portfolio: np.ndarray       # [cash, exposure, pnl_latent, trades_today, cooldown_step]
    
    # 4b. Indicateurs techniques (16 features par TF)
    ind_5m: Optional[dict] = None  # {rsi_14, macdh, ema_ratio, atr_pct, adx_14, ...} — barre courante 5m
    ind_1h: Optional[dict] = None  # {rsi_14, macdh, ema_ratio, atr_pct, adx_14, ...} — dernière 1h FERMÉE
    ind_4h: Optional[dict] = None  # {rsi_14, macdh, ema_ratio, atr_pct, adx_14, ...} — dernière 4h FERMÉE

    # 5. Intégrité (étape 2) : False → ABSTENTION obligatoire
    integrity_ok: bool = True
    atr_1h: Optional[ATR1hObservation] = None

    # 6. Géométrie des bougies et contextes (System-One)
    candle_shapes_5m: Optional[dict] = None     # lag 0..11 -> {body_signed, upper_wick, lower_wick, close_pos, range_atr}
    shape_1h_forming: Optional[dict] = None
    shape_1h_prev: Optional[dict] = None
    shape_4h_forming: Optional[dict] = None
    shape_4h_prev: Optional[dict] = None
    range_ctx_4h: Optional[dict] = None
    slope_1h_8: Optional[float] = None
    slope_4h_6: Optional[float] = None
    slope_sign_agreement: Optional[float] = None
    # ── v6B-F (mandat 2026-11-07) : position du dernier close fermé dans le
    # range glissant CLK des dernières bougies FERMÉES
    # 4h→6 bougies ; 24h→24 bougies de 1h. Ancre = contenants fermés
    # précédents (g−N..g−1 COMPLETE), contenant en formation EXCLU —
    # parité strict avec le préflight (bougies clôturées, barre décisionnelle
    # exclue, ancre decision_open_ts−5m). Fenêtre incomplète → None (jamais 0).
    range_pos_4h: Optional[float] = None
    range_pos_24h: Optional[float] = None


class NestedStateBuilder:
    """Construit les LivingStateSnapshot depuis une timeline 5m unique.

    Deux modes :
      - `build_series(df)`   : pré-calcul vectorisé pour le backtest/recherche
                               (retourne des tableaux de contenants alignés) ;
      - `snapshot(i)`        : extraction causale à la clôture de la barre i,
                               utilisable en live (barre par barre).

    Invariants vérifiés (étape 2 — contrôle d'intégrité) :
      OHLC cohérent (H ≥ max(O,C), L ≤ min(O,C)), pas de NaN/inf, volume ≥ 0,
      historique minimum (48 barres 4h + 1 contenant fermé de chaque échelle).
    """

    MIN_BARS = 6 * BARS_PER_4H + BARS_PER_4H   # 6 blocs 4h fermés + 4h courante + marge (336 barres)

    def __init__(self, df: pd.DataFrame):
        """df : DataFrame 5m indexé par timestamp, colonnes open/high/low/close/volume + indicateurs."""
        cols = ["open", "high", "low", "close", "volume"]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes dans la timeline 5m : {missing}")
        self.df = df
        self.o = df["open"].to_numpy(np.float64)
        self.h = df["high"].to_numpy(np.float64)
        self.l = df["low"].to_numpy(np.float64)
        self.c = df["close"].to_numpy(np.float64)
        self.v = df["volume"].to_numpy(np.float64)
        self.ts = df.index
        self.n = len(df)
        
        # Indicateurs techniques (16 colonnes, optionnels)
        self.indicators = {}
        ind_cols = ["rsi_14", "macdh_12_26_9", "ema_20_ratio", "atr_pct", "adx_14", "di_delta",
                   "bb_percent_b_20_2", "obv_slope", "volume_ratio_20", "volatility_ratio_14_50",
                   "fib_ratio", "price_action", "vwap_ratio", "market_structure", "bb_width_20_2", "log_return"]
        for col in ind_cols:
            if col in df.columns:
                self.indicators[col] = df[col].to_numpy(np.float64)
            else:
                self.indicators[col] = np.full(self.n, np.nan, dtype=np.float64)

        # Phases dans les contenants (vectorisées — positions absolues dans la grille)
        minutes = self.ts.minute.to_numpy()
        hours = self.ts.hour.to_numpy()
        self.k_1h = minutes // 5 + 1                      # 1..12
        self.m_4h = (hours % 4) * BARS_PER_1H + self.k_1h  # 1..48

        # Rang de chaque barre dans son contenant (0-based) : k-1 et m-1
        self._pos_1h = self.k_1h - 1
        self._pos_4h = self.m_4h - 1

        self._precompute_containers()
        self.canonical_atr_1h = canonical_atr_1h(self)

    # ─── Pré-calcul vectorisé des contenants vivants ──────────────────────────
    def _precompute_containers(self):
        """Calcule, pour CHAQUE barre i, l'état RUNNING de ses contenants
        1h/4h (jusqu'à i inclus) et les niveaux des contenants FERMÉS
        précédents — le tout strictement causal."""
        n = self.n

        # Identifiant entier de chaque contenant (changement → nouveau groupe).
        # pandas 2+/3 : ts.view('int64') supprimé — conversion explicite via numpy.
        ts_ns = self.ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        # Contenant 1h : l'heure civile ; contenant 4h : bloc de 4 heures.
        id_1h = ts_ns // (3600 * 10**9)
        id_4h = ts_ns // (4 * 3600 * 10**9)

        def running(grp_id):
            """OHLCV running du contenant en cours, à chaque barre incluse."""
            # open du contenant = open de la 1re barre du groupe
            first_idx = pd.Series(np.arange(n)).groupby(grp_id).transform("first")
            open_run = self.o[first_idx.to_numpy()]
            high_run = pd.Series(self.h).groupby(grp_id).cummax().to_numpy()
            low_run = pd.Series(self.l).groupby(grp_id).cummin().to_numpy()
            vol_run = pd.Series(self.v).groupby(grp_id).cumsum().to_numpy()
            return open_run, high_run, low_run, vol_run

        self.run_1h = running(id_1h)
        self.run_4h = running(id_4h)

        # Niveaux des contenants FERMÉS précédents (complets, donc causaux)
        def prev_closed(grp_id):
            g_o = pd.Series(self.o).groupby(grp_id).first()
            g_h = pd.Series(self.h).groupby(grp_id).max()
            g_l = pd.Series(self.l).groupby(grp_id).min()
            g_c = pd.Series(self.c).groupby(grp_id).last()
            g_v = pd.Series(self.v).groupby(grp_id).sum()
            closed = pd.DataFrame({"o": g_o, "h": g_h, "l": g_l, "c": g_c, "v": g_v})
            closed_prev = closed.shift(1)  # contenant précédent (NaN pour le 1er)
            # ré-indexe sur chaque barre via son id de contenant
            aligned = closed_prev.reindex(grp_id).to_numpy()
            return aligned

        self.prev_1h = prev_closed(id_1h)   # (n, 5) — NaN si pas de contenant précédent
        self.prev_4h = prev_closed(id_4h)

        self.id_1h = id_1h
        self.id_4h = id_4h

        # ── v6B-F : ranges glissants multi-bougies clôturées ────────────────
        # pos du close du DERNIER contenant fermé (g−1) dans le window range
        # [min low, max high][g−N..g−1], fenêtre incomplète/dégénérée → NaN
        # (None au snapshot). DÉFINITION PRÉFLIGHT STRICTE (déférence à
        # scripts/diagnostics/preflight_v6bf_features.py : barres fermées,
        # barre de décision exclue, ancre decision_open_ts−5m).
        self.fpos_4h = self._rolling_range_pos(self.id_4h, n_win=6, per=BARS_PER_4H)
        self.fpos_24h = self._rolling_range_pos(self.id_1h, n_win=24, per=BARS_PER_1H)

        # Contenants fermés complets pour calcul de pentes
        closed_1h_series = pd.Series(self.c).groupby(id_1h).last()
        counts_1h = pd.Series(1, index=np.arange(n)).groupby(id_1h).sum()
        self.valid_1h_closed = closed_1h_series[counts_1h == BARS_PER_1H]

        closed_4h_series = pd.Series(self.c).groupby(id_4h).last()
        counts_4h = pd.Series(1, index=np.arange(n)).groupby(id_4h).sum()
        self.valid_4h_closed = closed_4h_series[counts_4h == BARS_PER_4H]

        # Séquence 5m brute (O,H,L,C,V,wicks,corps) — fenêtre LOOKBACK_SEQ
        wick_up = self.h - np.maximum(self.o, self.c)
        wick_dn = np.minimum(self.o, self.c) - self.l
        body = self.c - self.o
        self.bars_5m = np.column_stack([self.o, self.h, self.l, self.c, self.v,
                                        wick_up, wick_dn, body])

    def _rolling_range_pos(self, grp_id, n_win: int, per: int) -> np.ndarray:
        """v6B-F : pos = (close[dernier contenant FERMÉ] − lo_fenêtre) /
        (hi_fenêtre − lo_fenêtre), fenêtre = {g−n_win..g−1} contenants fermés
        chacun COMPLET (per barres), contenant en formation g exclu.
        Vectorisé par contenant (déférence causale stricte). NaN si :
        contenant g−n_win..g−1 non tous présents/complets, ou range dégénéré
        (hi−lo ≤ 1e-9 × referent close). Jamais de substitution par 0.
        """
        g = pd.Series(np.arange(self.n)).groupby(pd.Series(grp_id))
        lo = pd.Series(self.l).groupby(pd.Series(grp_id)).min().sort_index()
        hi = pd.Series(self.h).groupby(pd.Series(grp_id)).max().sort_index()
        cl = pd.Series(self.c).groupby(pd.Series(grp_id)).last().sort_index()
        cnt = g.count().sort_index()   # nb barres par contenant (SUM = bug d'index)
        # Trou de données → contenant ABSENT : reindex sur l'intervalle complet
        # d'ids pour que rolling traverse les trous (NaN) au lieu de les coller.
        full_idx = np.arange(lo.index.min(), lo.index.max() + 1)
        lo = lo.reindex(full_idx)
        hi = hi.reindex(full_idx)
        cl = cl.reindex(full_idx)
        cnt = cnt.reindex(full_idx).fillna(0)
        # fenêtre {g−n_win..g−1} : rolling sur les ids, décalée de 1
        lo_w = lo.rolling(n_win, min_periods=n_win).min().shift(1)
        hi_w = hi.rolling(n_win, min_periods=n_win).max().shift(1)
        ref_close = cl.shift(1)                  # close du dernier contenant fermé
        complete = (cnt == per).astype(np.float64)
        all_complete = complete.rolling(n_win, min_periods=n_win).min().shift(1)
        lo_b = lo_w.reindex(grp_id).to_numpy(dtype=np.float64)
        hi_b = hi_w.reindex(grp_id).to_numpy(dtype=np.float64)
        ref_b = ref_close.reindex(grp_id).to_numpy(dtype=np.float64)
        ok_b = (all_complete.reindex(grp_id).to_numpy(dtype=np.float64) == 1.0)
        rng_b = hi_b - lo_b
        # division vectorisée (0/0 → NaN : fenêtre incomplète, jamais 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pos = (ref_b - lo_b) / rng_b
        deg = ok_b & np.isfinite(pos) & (rng_b <= 1e-9 * np.abs(ref_b))
        pos[~ok_b] = np.nan
        pos[deg] = np.nan
        return pos

    # ─── Intégrité (étape 2) ─────────────────────────────────────────────────
    def _integrity(self, i: int) -> bool:
        if i < self.MIN_BARS:
            return False
        win = self.bars_5m[i - BARS_PER_4H:i + 1]
        timestamps = self.ts[i - BARS_PER_4H:i + 1].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        if (np.diff(timestamps) != 300 * 10**9).any():
            return False
        if not np.isfinite(win).all():
            return False
        o, h, l, v = self.o[i], self.h[i], self.l[i], self.v[i]
        if h < max(o, self.c[i]) or l > min(o, self.c[i]) or l > h or v < 0:
            return False
        if not np.isfinite(self.prev_1h[i]).all() or not np.isfinite(self.prev_4h[i]).all():
            return False
        return True

    # ─── Extraction du snapshot à la clôture de la barre i ───────────────────
    def snapshot(self, i: int,
                 portfolio: Optional[np.ndarray] = None) -> LivingStateSnapshot:
        """Construit S_i — strictement causal (barres ≤ i uniquement)."""
        if portfolio is None:
            portfolio = np.zeros(5, dtype=np.float64)

        o1, h1, l1, v1 = (self.run_1h[k][i] for k in range(4))
        o4, h4, l4, v4 = (self.run_4h[k][i] for k in range(4))
        close = self.c[i]

        rng1 = max(h1 - l1, 1e-12)
        rng4 = max(h4 - l4, 1e-12)

        # Sweeps vs contenants FERMÉS précédents (réintégration exigée)
        ph1, pl1 = self.prev_1h[i][1], self.prev_1h[i][2]
        ph4, pl4 = self.prev_4h[i][1], self.prev_4h[i][2]
        sweep_h1 = int(np.isfinite(ph1) and self.h[i] > ph1 and close < ph1)
        sweep_l1 = int(np.isfinite(pl1) and self.l[i] < pl1 and close > pl1)
        sweep_h4 = int(np.isfinite(ph4) and self.h[i] > ph4 and close < ph4)
        sweep_l4 = int(np.isfinite(pl4) and self.l[i] < pl4 and close > pl4)

        seq_start = max(0, i - LOOKBACK_SEQ + 1)
        seq = self.bars_5m[seq_start:i + 1]
        if len(seq) < LOOKBACK_SEQ:  # padding zéro à gauche (début de série)
            seq = np.vstack([np.zeros((LOOKBACK_SEQ - len(seq), N_FEATURES_5M)), seq])

        # Calcul des caractéristiques géométriques et contextes (System-One)
        atr_obs = self.canonical_atr_1h.observation(i, close)
        atr_val = atr_obs.value if (atr_obs is not None and atr_obs.available) else None

        # ── Calcul des 9 features System-One (découplées) ──────────────
        # Chaque feature est calculée indépendamment. Une shape 5m dégénérée
        # (doji parfait O=H=L=C) ne doit PAS annuler les pentes ou le range_ctx.
        # Le dict shapes_5m omet les lags dégénérés (partiel autorisé).
        # integrity_ok exige : ATR + les deux pentes + range_ctx + les 4 shapes h.
        shapes_5m = {}
        shape_1h_forming = None
        shape_1h_prev = None
        shape_4h_forming = None
        shape_4h_prev = None
        rctx_4h = None
        s1 = None
        s4 = None
        accord = None
        # v6B-F : ranges POS indépendants de l'ATR (ratio de prix pur) —
        # l'indisponibilité vient de la fenêtre, pas de l'ATR
        fpos_4h_v = float(self.fpos_4h[i]) if np.isfinite(self.fpos_4h[i]) else None
        fpos_24h_v = float(self.fpos_24h[i]) if np.isfinite(self.fpos_24h[i]) else None

        if atr_val is not None and atr_val > 0:
            # 1. 12 dernières barres 5m — dojis tolérés (omis du dict, pas d'arrêt)
            for lag in range(12):
                idx = i - lag
                if idx < 0:
                    break
                cs = candle_shape(self.o[idx], self.h[idx], self.l[idx], self.c[idx], atr_val)
                if cs is not None:
                    shapes_5m[lag] = cs
                # doji → on passe au lag suivant, pas d'arrêt

            # 2. 1h en formation et 1h précédent fermé
            shape_1h_forming = candle_shape(o1, h1, l1, close, atr_val)
            shape_1h_prev = candle_shape(self.prev_1h[i][0], self.prev_1h[i][1],
                                         self.prev_1h[i][2], self.prev_1h[i][3], atr_val)

            # 3. 4h en formation et 4h précédent fermé
            shape_4h_forming = candle_shape(o4, h4, l4, close, atr_val)
            shape_4h_prev = candle_shape(self.prev_4h[i][0], self.prev_4h[i][1],
                                         self.prev_4h[i][2], self.prev_4h[i][3], atr_val)

            # 4. range_ctx du 4h précédent
            rctx_4h = range_ctx(close, ph4, pl4, atr_val)

            # 5. pente 1h (8 clôtures fermées)
            cur_1h = self.id_1h[i]
            prev_8_ids = np.arange(cur_1h - 8, cur_1h)
            if all(k in self.valid_1h_closed.index for k in prev_8_ids):
                closes_8 = self.valid_1h_closed.loc[prev_8_ids].to_numpy()
                s1 = slope_atr(closes_8, atr_val)

            # 6. pente 4h (6 clôtures fermées)
            cur_4h = self.id_4h[i]
            prev_6_ids = np.arange(cur_4h - 6, cur_4h)
            if all(k in self.valid_4h_closed.index for k in prev_6_ids):
                closes_6 = self.valid_4h_closed.loc[prev_6_ids].to_numpy()
                s4 = slope_atr(closes_6, atr_val)

            # 7. accord de signe (None si l'une des pentes manque)
            if s1 is not None and s4 is not None:
                accord = float(np.sign(s1) == np.sign(s4) and s1 != 0 and s4 != 0)

        # ── Intégrité structurelle ────────────────────────────────────
        # Toutes les features de contexte et les 12 formes 5m (lags 0..11)
        # sont exigées : aucun 0.0 de substitution n'est toléré.
        context_ok = (s1 is not None and s4 is not None and accord is not None
                      and rctx_4h is not None
                      and shape_1h_forming is not None and shape_1h_prev is not None
                      and shape_4h_forming is not None and shape_4h_prev is not None
                      and len(shapes_5m) == 12)
        integrity = bool(self._integrity(i) and context_ok)

        shapes_5m_out = shapes_5m if len(shapes_5m) == 12 else None
        
        # Indicateurs techniques à t (causal)
        ind_5m_dict = {k: float(v[i]) if np.isfinite(v[i]) else None 
                      for k, v in self.indicators.items()}
        
        # ── Indicateurs techniques pour les dernières bougies FERMÉES (1h et 4h) ──
        # ind_1h = indicateurs de la dernière barre où id_1h[idx] != id_1h[i]
        # ind_4h = indicateurs de la dernière barre où id_4h[idx] != id_4h[i]
        ind_1h_dict = None
        ind_4h_dict = None
        
        # Recherche de la dernière barre 1h fermée (avant la 1h courante)
        cur_id_1h = self.id_1h[i]
        idx_last_1h = None
        for idx in range(i - 1, -1, -1):
            if self.id_1h[idx] != cur_id_1h:
                idx_last_1h = idx
                break
        
        if idx_last_1h is not None and idx_last_1h >= 0:
            ind_1h_dict = {k: float(v[idx_last_1h]) if np.isfinite(v[idx_last_1h]) else None 
                          for k, v in self.indicators.items()}
        
        # Recherche de la dernière barre 4h fermée (avant la 4h courante)
        cur_id_4h = self.id_4h[i]
        idx_last_4h = None
        for idx in range(i - 1, -1, -1):
            if self.id_4h[idx] != cur_id_4h:
                idx_last_4h = idx
                break
        
        if idx_last_4h is not None and idx_last_4h >= 0:
            ind_4h_dict = {k: float(v[idx_last_4h]) if np.isfinite(v[idx_last_4h]) else None 
                          for k, v in self.indicators.items()}

        return LivingStateSnapshot(
            timestamp=self.ts[i],
            price=close,
            bar_5m=self.bars_5m[i].copy(),
            seq_5m=seq,
            phase_1h=self.k_1h[i] / BARS_PER_1H,
            running_1h=np.array([o1, h1, l1, v1]),
            pos_in_1h=float(np.clip((close - l1) / rng1, 0.0, 1.0)),
            sweep_high_1h=sweep_h1,
            sweep_low_1h=sweep_l1,
            prev_1h=self.prev_1h[i].copy(),
            phase_4h=self.m_4h[i] / BARS_PER_4H,
            running_4h=np.array([o4, h4, l4, v4]),
            pos_in_4h=float(np.clip((close - l4) / rng4, 0.0, 1.0)),
            sweep_high_4h=sweep_h4,
            sweep_low_4h=sweep_l4,
            prev_4h=self.prev_4h[i].copy(),
            portfolio=np.asarray(portfolio, dtype=np.float64),
            ind_5m=ind_5m_dict,
            ind_1h=ind_1h_dict,
            ind_4h=ind_4h_dict,
            integrity_ok=integrity,
            atr_1h=atr_obs,
            candle_shapes_5m=shapes_5m_out,
            shape_1h_forming=shape_1h_forming,
            shape_1h_prev=shape_1h_prev,
            shape_4h_forming=shape_4h_forming,
            shape_4h_prev=shape_4h_prev,
            range_ctx_4h=rctx_4h,
            slope_1h_8=s1,
            slope_4h_6=s4,
            slope_sign_agreement=accord,
            range_pos_4h=fpos_4h_v,
            range_pos_24h=fpos_24h_v,
        )

    def __len__(self):
        return self.n
