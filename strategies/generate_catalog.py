#!/usr/bin/env python3
"""Generate ADAN strategy + pattern catalogues (deterministic).

Strategies: named trading rules (S001..). Patterns: named detection
primitives expanded into causal templates (timeframe x confirmation x
lookback). A template is an *instantiable detector specification*, not a
claim of 2000 distinct classic named patterns. No performance claim.
"""
import csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (name, regime, direction L/S/B, rule summary, timeframes)
FAM = {}
def fam(key, objects, sl, tp, feats):
    FAM[key] = dict(objects=objects, sl=sl, tp=tp, feats=feats)

fam("GEOMETRY_SR_FIB", ["fractal_pivots","sr_clusters","swing_leg","fib_levels","trendline","channel"],
    "structural invalidation beyond level/zone minus buffer",
    "next opposing level, measured move or fib extension",
    ["dist_nearest_support_atr","dist_nearest_resistance_atr","sr_touch_count","fib_level_touched","swing_structure_state"])
fam("TREND_SYSTEMS", ["ema","sma","donchian","ichimoku_cloud","supertrend","parabolic_sar","regression_channel"],
    "indicator line / ATR trail / opposite band",
    "trailing indicator or measured extension",
    ["trend_alignment_score","indicator_spread_atr","cloud_position","donchian_breakout_flag"])
fam("VOLATILITY_BANDS", ["bollinger","keltner","ma_envelope","atr_channel","garch_sigma"],
    "band re-entry or k*sigma beyond trigger bar",
    "midline, opposite band or trailing band",
    ["bb_percent_b","bb_width_pctile_100","ttm_squeeze_on","envelope_position_pct","garch_sigma_ratio"])
fam("CHART_PATTERNS", ["neckline","pattern_height","triangle_bounds","flag_channel","wedge_bounds"],
    "beyond right shoulder / second bottom / pattern boundary",
    "measured height projected from breakout point",
    ["pattern_confirmed","pattern_age_bars","dist_to_neckline_atr","measured_target_atr"])
fam("CANDLE_TRIGGERS", ["candle_body_wicks","sr_level","fib_level","prior_swing"],
    "beyond pattern extreme wick",
    "next level or 2-3R measured",
    ["pinbar_score","engulfing_flag","inside_bar_flag","rejection_wick_ratio"])
fam("OSCILLATORS_DIVERGENCE", ["rsi","macd","stochastic","cci","williams_r","roc","pivot_oscillator_values"],
    "beyond second pivot / oscillator invalidation",
    "next resistance/support or oscillator midline",
    ["bullish_divergence_strength","bearish_divergence_strength","oscillator_at_pivot"])
fam("VOLUME_FLOW", ["vwap","volume_profile","obv","cvd","taker_delta","volume_nodes"],
    "exit of value area / below node / beyond pivot",
    "POC, VAH/VAL, VWAP band or next node",
    ["dist_vwap_sigma","dist_poc_atr","obv_slope","cvd_divergence","volume_zscore"])
fam("PRICE_ACTION_SMC", ["liquidity_pools","order_block","fair_value_gap","breaker_block","bos_choch"],
    "beyond swept wick / block extreme / imbalance edge",
    "opposing liquidity pool or premium/discount target",
    ["sweep_flag","in_order_block","in_fvg","bos_flag","choch_flag","premium_discount_pos"])
fam("MULTITIMEFRAME_SESSION", ["htf_trend","mtf_pullback","ltf_trigger","session_range"],
    "below ltf structure / session range opposite extreme",
    "htf level or measured session range",
    ["htf_bias","mtf_oscillator_extreme","ltf_trigger_flag","session_range_pos"])
fam("MEAN_REVERSION", ["rolling_mean","rolling_std","zscore","ou_band","bollinger"],
    "k*sigma beyond entry extreme",
    "mean / zscore zero crossing",
    ["zscore_50","dist_mean_atr","reversion_speed"])
fam("DERIVATIVES_MICRO", ["funding_rate","open_interest","liquidations","basis","taker_ratio"],
    "beyond liquidation wick / cascade low",
    "funding normalization / OI unwind target",
    ["funding_zscore","oi_change_24h","taker_buy_ratio","basis_bps"])
fam("CLASSIC_SCHOOLS", ["wyckoff_schematic","dow_structure","vsa_volume_signature","gann_fan","elliott_impulse"],
    "schematic invalidation (spring/upthrust low, last pivot)",
    "schematic measured objective / next structure",
    ["wyckoff_phase","structure_hh_hl_state","vsa_no_demand_flag"])

STRATS = [
# GEOMETRY_SR_FIB
("GEOMETRY_SR_FIB","Horizontal SR Bounce (2+ taps)","RANGE_OR_PULLBACK","L","close in SR zone built from >=2 confirmed fractal clusters (~0.3 ATR) + bullish rejection candle",["1h","4h","1d"]),
("GEOMETRY_SR_FIB","Horizontal SR Fade at Resistance","RANGE","S","short setup at confirmed resistance cluster with rejection (long-only ADAN: inverted/exit signal)",["1h","4h","1d"]),
("GEOMETRY_SR_FIB","SR Breakout and Retest Flip","TREND_START","L","HTF close beyond level on volume>1.5x avg, retest holds level as support without close back inside",["1h","4h"]),
("GEOMETRY_SR_FIB","Range Fade Boundaries","RANGE","B","fade extremes of confirmed range when structure intact, exit mid-range or opposite boundary",["1h","4h"]),
("GEOMETRY_SR_FIB","Fibonacci Golden Pocket Pullback 50-61.8","TREND_PULLBACK","L","impulse leg >2.5 ATR(1d), retracement touches 0.50-0.618 zone + rejection candle",["4h","1d"]),
("GEOMETRY_SR_FIB","Fibonacci Shallow Retracement 23.6-38.2","STRONG_TREND","L","strong impulse, shallow correction stops 23.6-38.2 with rejection",["4h","1d"]),
("GEOMETRY_SR_FIB","Fibonacci Deep Retracement 61.8-78.6","TREND_PULLBACK","L","deep correction into 61.8-78.6 zone with divergence/rejection confluence",["4h","1d"]),
("GEOMETRY_SR_FIB","Fibonacci Extension Measured Move","TREND","L","ABC leg: target C + 1.618*(B-A) after retracement C of impulse AB",["1h","4h","1d"]),
("GEOMETRY_SR_FIB","Fibonacci Confluence (Fib+SR+Trendline)","TREND_PULLBACK","L","fib zone overlaps SR cluster and trendline; entry on rejection at overlap",["4h","1d"]),
("GEOMETRY_SR_FIB","Fibonacci Time Zones / Time Projection","TREND","L","next fib time window from impulse start aligns with expected impulse resumption",["1d"]),
("GEOMETRY_SR_FIB","Trendline Bounce (2+ touches)","TREND_PULLBACK","L","rising trendline with >=2 confirmed touches, close holds above line after test",["1h","4h","1d"]),
("GEOMETRY_SR_FIB","Trendline Break and Retest","REVERSAL","L","close beyond trendline through >=3 touches, retest holds",["1h","4h"]),
("GEOMETRY_SR_FIB","Rising/Falling Channel Support Bounce","TREND","L","parallel channel from confirmed pivots, long at lower boundary in up-channel",["1h","4h"]),
("GEOMETRY_SR_FIB","Channel Breakout (Donchian-like geometry)","TREND_START","L","close outside channel on volume, measured height target",["1h","4h","1d"]),
("GEOMETRY_SR_FIB","Supply/Demand Zone Bounce","RANGE_OR_PULLBACK","B","fresh (untested) demand/supply zone from displacement leg, price returns and rejects",["1h","4h"]),
("GEOMETRY_SR_FIB","Liquidity Sweep and Reintegration","RANGE","B","wick beyond prior low/high (stop hunt) with close back inside + displacement opposite",["1h","4h"]),
("GEOMETRY_SR_FIB","BOS Trend Continuation Pullback","TREND","L","break of structure in trend direction, pullback to broken level/FVG holds",["1h","4h","5m"]),
("GEOMETRY_SR_FIB","CHoCH Reversal Pullback","REVERSAL","B","change of character against prior trend, first pullback to mitigation/FVG in new direction",["1h","4h"]),
("GEOMETRY_SR_FIB","Equal Highs/Liquidity Pool Raid Reversal","RANGE","B","equal highs raided (wick above, close below) then shift down; mirrored for equal lows",["1h","4h"]),
("GEOMETRY_SR_FIB","Premium/Discount Zone Mean Reversion","RANGE","B","deal range from last swing high/low: long discount (<0.5), short premium (>0.5) with trigger",["1h","4h","1d"]),
("GEOMETRY_SR_FIB","Fair Value Gap Mitigation Entry","TREND_PULLBACK","L","3-candle imbalance in trend direction, price returns into gap and rejects",["5m","1h","4h"]),
("GEOMETRY_SR_FIB","Order Block Mitigation Entry","TREND_PULLBACK","L","last down-candle before displacement up (order block), retest of block zone rejects",["5m","1h","4h"]),
("GEOMETRY_SR_FIB","Breaker Block Retest","REVERSAL","B","failed order block becomes breaker; retest from opposite side confirms new direction",["1h","4h"]),
("GEOMETRY_SR_FIB","Mitigation Block Retest","STRUCTURE","B","price returns to origin block of internal shift after liquidity grab, rejects",["1h","4h"]),
("GEOMETRY_SR_FIB","Inversion Fair Value Gap","REVERSAL","B","FVG crossed and closed through becomes inversion zone; retest confirms flip",["1h","4h"]),
("GEOMETRY_SR_FIB","Session High/Low Sweep Reversal","INTRADAY","B","sweep of prior session extreme with immediate displacement back inside",["5m","1h"]),
("GEOMETRY_SR_FIB","Round Number Rejection (10k/50k BTC levels)","RANGE","B","rejection wick at major round price level with volume climax opposite",["1d","4h"]),
("GEOMETRY_SR_FIB","Prior Day/Week High-Low Bounce","INTRADAY","B","bounce/fade at PDH/PDL or PWH/PWL levels known at day open",["1h","4h","1d"]),
# TREND_SYSTEMS
("TREND_SYSTEMS","Williams Alligator Awakening","TRENDING","L","SMMA lips>teeth>jaw unshifted causal, spread>% of price and widening, close above lips",["1h","4h","1d"]),
("TREND_SYSTEMS","Turtle Donchian 20 Breakout","BIG_TREND","L","close > highest high 20d",["1d"]),
("TREND_SYSTEMS","Turtle Donchian 55 Breakout","BIG_TREND","L","close > highest high 55d",["1d"]),
("TREND_SYSTEMS","Donchian Exit Opposite 10/20","TREND","B","exit on close beyond opposite Donchian (system core exit module)",["1d","4h"]),
("TREND_SYSTEMS","Ichimoku Cloud Breakout + Tenkan>Kijun","TREND","L","close above cloud (future-span values known causally at t), Tk>Kj, Chikou free above past price",["4h","1d"]),
("TREND_SYSTEMS","Ichimoku Kijun Bounce","TREND_PULLBACK","L","uptrend above cloud, pullback to Kijun holds with bullish candle",["1h","4h"]),
("TREND_SYSTEMS","EMA 20/50/200 Bull Alignment Pullback","TREND","L","EMA50>EMA200 on HTF, dip to EMA20(1h/4h) + rejection",["1h","4h","1d"]),
("TREND_SYSTEMS","EMA Golden Cross Continuation","TREND","L","EMA50 crosses above EMA200, entry on first pullback hold",["1d","4h"]),
("TREND_SYSTEMS","SuperTrend Flip Long","TREND","L","close crosses above bearish SuperTrend band (ATR trailing, causal)",["1h","4h","1d"]),
("TREND_SYSTEMS","ADX DI Directional Strength Filter+Trigger","TREND","L","ADX>25 rising and DI+>DI-, entry at DI cross or pullback",["4h","1d"]),
("TREND_SYSTEMS","MACD Trend Pullback Zero-Line Bounce","TREND","L","MACD>0 uptrend, histogram pullback to zero line recovers",["1h","4h"]),
("TREND_SYSTEMS","Parabolic SAR Flip with Trend Filter","TREND","L","SAR flips below price while price>EMA200",["1h","4h","1d"]),
("TREND_SYSTEMS","Kaufman Adaptive MA (KAMA) Pullback","TREND","L","price above rising KAMA, dip to KAMA holds",["1h","4h","1d"]),
("TREND_SYSTEMS","Hull MA Trend Ride","TREND","L","Hull(55) rising and price above, shallow pullback entry",["1h","4h"]),
("TREND_SYSTEMS","TEMA Triple EMA Pullback","TREND","L","TEMA9>21>55 alignment, dip to TEMA21",["1h","4h"]),
("TREND_SYSTEMS","Linear Regression Channel Ride","TREND","L","residuals bounce at lower channel rail (slope>0 regression 20-50)",["1h","4h"]),
("TREND_SYSTEMS","Awesome Oscillator Zero-Line Pullback","TREND","L","AO>0, pullback bars shrink toward zero then expand up",["1h","4h"]),
("TREND_SYSTEMS","Gann Fan Bounce (1x1)","TREND","L","rising 1x1 Gann ray from confirmed swing low holds on test",["1d","4h"]),
("TREND_SYSTEMS","Hurst / Time Cycle Upswing Window","CYCLICAL","L","short-term cycle low due (length measured on past cycles) + price trigger up",["1d"]),
("TREND_SYSTEMS","Moving Average Ribbon Extension","TREND","L","price extends above ribbon without close below fastest ribbon MA",["1h","4h"]),
("TREND_SYSTEMS","Breakout Above 200DMA Pullback","TREND","L","close > SMA200(daily), first dip holding broken level",["1d"]),
("TREND_SYSTEMS","Higher Highs Structure Ride (Dow)","TREND","L","sequence HH/HL confirmed, entry on HL hold",["1h","4h","1d"]),
("TREND_SYSTEMS","Moving Average Cluster Compression Breakout","COMPRESSION","L","all MAs converge (cluster width percentile low), close expands in trend direction",["1h","4h"]),
("TREND_SYSTEMS","Volume-Confirmed Trend Day Continuation","TREND","L","close near high, volume >1.5x avg, next-day continuation trigger",["1d"]),
("TREND_SYSTEMS","Chandelier Exit Trailing System","TREND","L","long while close > highest high - 3*ATR (trailing module as standalone system)",["1h","4h","1d"]),
("TREND_SYSTEMS","Three Moving Average Funnel (5/13/34)","TREND","L","fast>mid>slow funnel expanding, dip to mid",["1h","4h"]),
("TREND_SYSTEMS","Ichimoku + Donchian Confluence Breakout","TREND","L","simultaneous cloud break and 20d Donchian break (double confirmation)",["1d","4h"]),
("TREND_SYSTEMS","Trend Strength Persistence (ADX slope)","TREND","L","ADX rising for >=3 bars above 20 with DI spread widening",["4h","1d"]),
# VOLATILITY_BANDS
("VOLATILITY_BANDS","Bollinger Mean Reversion at Lower Band","CALM_RANGE","L","ADX<20, close below BB lower then re-enters band; target midline",["1h","4h"]),
("VOLATILITY_BANDS","Bollinger Upper-Band Walk Ride","TREND","L","close tags upper band repeatedly (%B>=1) in uptrend, ride midline trail",["1h","4h"]),
("VOLATILITY_BANDS","Bollinger Squeeze Breakout","COMPRESSION_EXPANSION","L","BB width in lowest 15pct of 100 bars, close beyond band on volume",["1h","4h"]),
("VOLATILITY_BANDS","TTM Squeeze Release","COMPRESSION_EXPANSION","L","BB inside Keltner >=6 bars then releases beyond KC with momentum sign",["1h","4h"]),
("VOLATILITY_BANDS","Keltner Channel Breakout","VOLATILITY_EXPANSION","L","close beyond Keltner extreme after compression",["1h","4h"]),
("VOLATILITY_BANDS","MA Envelope Lower Bounce in Uptrend","TREND_PULLBACK","L","EMA200 rising, price touches lower envelope (-2/-4%) and reclaims",["4h","1d"]),
("VOLATILITY_BANDS","MA Envelope Upper Breakout Momentum","TREND","L","close beyond upper envelope with volume",["1h","4h"]),
("VOLATILITY_BANDS","ATR Channel Breakout (Highest High - n*ATR)","TREND","L","close > prior high + buffer k*ATR(20)",["1h","4h","1d"]),
("VOLATILITY_BANDS","NR7 / Inside Compression Breakout","COMPRESSION","L","7-bar narrowest range / inside bar, break of mother range in trend direction",["1d","4h"]),
("VOLATILITY_BANDS","Volatility Contraction Pattern (VCP) Base Breakout","BASE_BREAKOUT","L","successive contractions (ATR percentile falling) then close above pivot",["1d","4h"]),
("VOLATILITY_BANDS","Bollinger %B Tag at SR Confluence","REVERSAL","B","%B<0 tag exactly at support/fib zone, not in isolation",["1h","4h"]),
("VOLATILITY_BANDS","GARCH Sigma Regime Sizing Breakout","RISK_MODULATOR","L","Donchian breakout accepted only when conditional sigma not in panic spike",["1h","4h"]),
("VOLATILITY_BANDS","Realized Vol Compression to Expansion","COMPRESSION","B","20d realized vol percentile <10 then expansion bar direction",["1d","4h"]),
("VOLATILITY_BANDS","Volatility Band Walk Exit (Midline Cross)","TREND_EXIT","B","exit module: close below BB mid after upper walk",["1h","4h"]),
("VOLATILITY_BANDS","Standard Deviation Channel Mean Reversion (2sigma)","RANGE","B","z>2 stretch from 50-bar mean in range regime (ADX<20)",["1h","4h"]),
("VOLATILITY_BANDS","Donchian + ATR Position Sizing Volatility Target","VOL_TARGET","L","breakout entries sized inverse to ATR, constant risk budget",["1d"]),
("VOLATILITY_BANDS","Opening Range Volatility Expansion","INTRADAY","L","first-hour range compressed vs 20d median, break in HTF bias direction",["1h","5m"]),
("VOLATILITY_BANDS","EGARCH Shock Fade","VOL_SHOCK","B","negative EGARCH shock spike + capitulation candle, fade half-recovery",["1h","4h"]),
# CHART_PATTERNS
("CHART_PATTERNS","Double Bottom (W) Neckline Break","REVERSAL","L","two swing lows within 0.5 ATR, neckline (intervening high) broken on close",["1h","4h","1d"]),
("CHART_PATTERNS","Double Top (M) Neckline Break","REVERSAL","S","two swing highs within 0.5 ATR, neckline break down (ADAN: exit/short signal)",["1h","4h","1d"]),
("CHART_PATTERNS","Triple Bottom Breakdown-Up","REVERSAL","L","three tests of support floor, neckline break",["4h","1d"]),
("CHART_PATTERNS","Triple Top Breakdown-Down","REVERSAL","S","three tests of resistance, neckline break",["4h","1d"]),
("CHART_PATTERNS","Inverse Head and Shoulders","REVERSAL","L","L1>L2(head low),L3>L2, neckline break",["4h","1d"]),
("CHART_PATTERNS","Head and Shoulders Top","REVERSAL","S","mirror of inverse H&S",["4h","1d"]),
("CHART_PATTERNS","Ascending Triangle Breakout","CONTINUATION","L","flat resistance, rising lows, break up on volume",["1h","4h","1d"]),
("CHART_PATTERNS","Descending Triangle Breakdown","CONTINUATION","S","flat support, falling highs, break down",["1h","4h","1d"]),
("CHART_PATTERNS","Symmetrical Triangle Breakout","CONTINUATION","B","converging bounds, break in HTF bias direction",["1h","4h"]),
("CHART_PATTERNS","Bull Flag Continuation","CONTINUATION","L","sharp pole up, tight downward channel flag, break of flag high",["1h","4h","5m"]),
("CHART_PATTERNS","Bear Flag Continuation","CONTINUATION","S","sharp pole down, upward drift channel, break down",["1h","4h","5m"]),
("CHART_PATTERNS","Bull Pennant","CONTINUATION","L","pole then small symmetrical triangle consolidation, break up",["1h","4h"]),
("CHART_PATTERNS","Bear Pennant","CONTINUATION","S","pole down then pennant, break down",["1h","4h"]),
("CHART_PATTERNS","Falling Wedge Reversal","REVERSAL","L","converging down-sloping bounds making lower lows+highs, break of wedge top",["1h","4h","1d"]),
("CHART_PATTERNS","Rising Wedge Reversal","REVERSAL","S","converging up-sloping bounds, break down",["1h","4h","1d"]),
("CHART_PATTERNS","Rectangle Range Breakout","CONTINUATION","B","confirmed range >=threshold bars, close outside with volume, measured range target",["1h","4h"]),
("CHART_PATTERNS","Cup and Handle Breakout","CONTINUATION","L","rounded saucer base + handle drift, break handle high (needs >=weeks daily)",["1d"]),
("CHART_PATTERNS","Rounded Bottom (Saucer) Neckline Break","REVERSAL","L","gradual U base, break of right rim/neckline",["1d","4h"]),
("CHART_PATTERNS","V-Bottom Reversal Compression","REVERSAL","L","sharp V low, immediate retest of broken minor high",["1h","4h"]),
("CHART_PATTERNS","Diamond Top/Bottom Breakout","REVERSAL","B","expanding then contracting volatility diamond apex break",["4h","1d"]),
("CHART_PATTERNS","Broadening Formation Breakout Fade","EXPANSION","B","diverging bounds; fade failed breakout at extremes or follow confirmed break",["4h","1d"]),
("CHART_PATTERNS","Island Reversal Gap","REVERSAL","B","gap away, island cluster, gap back through island opposite",["1d","4h"]),
("CHART_PATTERNS","Breakaway Gap Continuation","TREND_START","L","gap beyond base/range with volume, hold above gap",["1d"]),
("CHART_PATTERNS","Runaway Gap Continuation","TREND","L","mid-trend gap in impulse direction, no fill within N bars",["1d","4h"]),
("CHART_PATTERNS","Exhaustion Gap Fade","EXHAUSTion","B","gap after extended move on climax volume, fade after island forms",["1d"]),
("CHART_PATTERNS","Measured Move Box (Base Breakout)","CONTINUATION","L","tight base after impulse, breakout projects base height 1:1 from new range",["1h","4h"]),
("CHART_PATTERNS","Coil / Volatility Contraction Base","CONTINUATION","L","progressive tightening ranges (VCP-like) break pivot",["1d","4h"]),
("CHART_PATTERNS","Three Drives Pattern (TTT)","REVERSAL","B","three pushes toward support/resistance with momentum decay each drive, third fails",["1h","4h"]),
("CHART_PATTERNS","Ascending Channel Flag Breakout","CONTINUATION","L","up-channel consolidation after impulse, break upper rail",["1h","4h"]),
("CHART_PATTERNS","Descending Channel Bounce","PULLBACK","L","down-drift channel in HTF uptrend, lower rail bounce",["1h","4h"]),
("CHART_PATTERNS","Rising Channel Breakdown Exit/Short","REVERSAL","S","close below rising channel lower rail after 2+ touches",["1h","4h"]),
("CHART_PATTERNS","Megaphone Failure Fade","REVERSAL","B","broadening extremes fail to extend (wick beyond + close back), fade to mid",["4h","1d"]),
# CANDLE_TRIGGERS (strategies = trigger AT a structural level)
("CANDLE_TRIGGERS","Pin Bar at Support/Fibonacci","REVERSAL","B","lower wick >=60% range, close in upper third, at SR/fib zone; mirrored shooting star at resistance",["1h","4h","1d"]),
("CANDLE_TRIGGERS","Bullish Engulfing at Support","REVERSAL","L","engulfing body >1.5x prev at confirmed support after >=3 down bars",["1h","4h"]),
("CANDLE_TRIGGERS","Bearish Engulfing at Resistance","REVERSAL","S","mirror at resistance",["1h","4h"]),
("CANDLE_TRIGGERS","Morning Star at Base","REVERSAL","L","long down, small body gap/hold, long up closing midpoint of first body",["1h","4h","1d"]),
("CANDLE_TRIGGERS","Evening Star at Top","REVERSAL","S","mirror at resistance/top",["1h","4h","1d"]),
("CANDLE_TRIGGERS","Three White Soldiers Pullback End","CONTINUATION","L","three strong up closes, entry on shallow pause close (not chase)",["1h","4h"]),
("CANDLE_TRIGGERS","Three Black Crows Top","REVERSAL","S","three strong down closes at resistance",["1h","4h"]),
("CANDLE_TRIGGERS","Inside Bar Breakout in Trend","CONTINUATION","L","inside bar(s) at trend pullback, break mother high",["1h","4h","1d"]),
("CANDLE_TRIGGERS","Outside Bar Reversal at Level","REVERSAL","B","outside bar engulfing range at SR extreme closing in new direction",["1h","4h"]),
("CANDLE_TRIGGERS","Harami at Support/Resistance","REVERSAL","B","body inside prior body at level + follow-through close",["1h","4h"]),
("CANDLE_TRIGGERS","Piercing Line / Dark Cloud Cover at Level","REVERSAL","B","piercing at support; dark cloud at resistance",["1h","4h"]),
("CANDLE_TRIGGERS","Doji at Trend Exhaustion + Divergence","REVERSAL","B","indecision candle at extreme with oscillator divergence",["1h","4h","1d"]),
("CANDLE_TRIGGERS","Marubozu Momentum Continuation","TREND","L","full-body expansion candle close near high on volume, enter continuation (no chase rule)",["1h","4h"]),
("CANDLE_TRIGGERS","Hammer After Liquidity Sweep","REVERSAL","L","sweep wick below low then hammer close in upper third",["1h","5m"]),
("CANDLE_TRIGGERS","Tweezer Bottoms at Support","REVERSAL","L","two equal lows (tweezer) at support + bullish close",["1h","4h"]),
("CANDLE_TRIGGERS","Kicking Signal at Climax","REVERSAL","B","gap body reversal candle after climax move",["1d","4h"]),
("CANDLE_TRIGGERS","Stick Sandwich / Matching Low Structure","REVERSAL","L","matched lows sandwich pattern at base",["1h","4h"]),
("CANDLE_TRIGGERS","Rise/Fall Three Methods Continuation","CONTINUATION","B","3-method continuation candle sequence in trend direction",["1h","4h"]),
# OSCILLATORS_DIVERGENCE
("OSCILLATORS_DIVERGENCE","RSI Bullish Divergence at Support","REVERSAL","L","price lower low, RSI higher low (RSI<45), at SR/fib",["1h","4h","1d"]),
("OSCILLATORS_DIVERGENCE","RSI Bearish Divergence at Resistance","REVERSAL","S","price higher high, RSI lower high",["1h","4h","1d"]),
("OSCILLATORS_DIVERGENCE","MACD Bullish Divergence","REVERSAL","L","price LL, MACD histogram/momentum HL at support",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Stochastic Bullish Divergence","REVERSAL","L","price LL, stochastic HL from oversold zone",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","CCI Divergence Reversal","REVERSAL","B","price extreme pivot vs CCI pivot divergence at level",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Connors RSI(2) Oversold in Uptrend","PULLBACK","L","close>SMA200 daily and RSI(2)<10 intraday; exit close>SMA5 or RSI2>70",["1d","4h"]),
("OSCILLATORS_DIVERGENCE","RSI(14) Oversold Bounce in Range","RANGE","L","RSI<30 in ADX<20 range with bullish candle",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","RSI Overbought Fade in Range","RANGE","S","RSI>70 in range at resistance",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Stochastic Fast Cross from Oversold in Uptrend","PULLBACK","L","%K crosses %D upward below 20 while HTF up",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Williams %R Range Reversal","RANGE","B","%R<-80 bounce at support / >-20 fade at resistance",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Rate of Change Momentum Thrust","MOMENTUM","L","ROC(12) crosses zero up with price above EMA50",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Fisher Transform Reversal at Level","REVERSAL","B","Fisher extreme reversal one-bar confirmation at SR",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Awesome Oscillator Saucer in Trend","PULLBACK","L","saucer pattern on AO in trend direction",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","MACD Zero-Line Pullback Continuation","TREND","L","already S09 variant trigger: MACD histogram contracts to zero line and re-expands",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Hidden Bullish Divergence (Trend Continuation)","CONTINUATION","L","price HL, RSI LL in uptrend (hidden bullish)",["1h","4h","1d"]),
("OSCILLATORS_DIVERGENCE","Hidden Bearish Divergence (Trend Continuation)","CONTINUATION","S","price LH, RSI HL in downtrend",["1h","4h","1d"]),
("OSCILLATORS_DIVERGENCE","Volume-Price Divergence Climax","REVERSAL","B","price makes extreme on declining volume/OBV",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Momentum Decay Three Drives","REVERSAL","B","three pushes to extreme with decaying ROC/RSI each push",["4h","1d"]),
("OSCILLATORS_DIVERGENCE","Stochastic Slow Trend Pullback","PULLBACK","L","slow stoch %K>50 crossing up after dip in uptrend",["4h","1d"]),
("OSCILLATORS_DIVERGENCE","RSI Range Failure Swings at Extremes","RANGE","B","RSI failure swing (break 70/30 then close back) at boundary",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","CCI Oversold Trend Pullback","PULLBACK","L","CCI<-100 dip in HTF uptrend recovers above -100",["1h","4h"]),
("OSCILLATORS_DIVERGENCE","Price vs RSI Ghost Divergence (Any-Pivot Decay)","REVERSAL","B","any-pivot momentum decay vs price push at level (generalized divergence score)",["1h","4h"]),
# VOLUME_FLOW
("VOLUME_FLOW","VWAP Bounce in Uptrend","TREND_PULLBACK","L","dip to session/anchored VWAP in uptrend with bullish rejection",["1h","5m"]),
("VOLUME_FLOW","VWAP 2-Sigma Stretch Mean Reversion","INTRADAY","B","price >2sigma from VWAP in range day, fade to VWAP",["5m","1h"]),
("VOLUME_FLOW","Anchored VWAP from Swing Low Breakout","TREND","L","AVWAP anchored at major low, acceptance above on volume",["1h","4h","1d"]),
("VOLUME_FLOW","Volume Profile VAL Bounce","RANGE","L","retest of value area low with long lower wick/volume node support",["1h","4h"]),
("VOLUME_FLOW","Volume Profile POC Magnet Rotation","RANGE","B","price rotates toward POC inside value area (mean-reversion to high-volume node)",["1h","4h"]),
("VOLUME_FLOW","Volume Profile Breakout Acceptance (VAH)","TREND_START","L","close above VAH with volume expansion, hold above",["1h","4h"]),
("VOLUME_FLOW","Low Volume Node Traversal Momentum","TREND","L","price accelerates through LVN toward next HVN (measured node-to-node)",["1h","4h"]),
("VOLUME_FLOW","OBV Breakout Confirmation Trend","TREND","L","price and OBV break highs together on expansion volume",["1h","4h","1d"]),
("VOLUME_FLOW","OBV Bearish Divergence Fade","REVERSAL","S","price HH, OBV LH at resistance",["1h","4h"]),
("VOLUME_FLOW","CVD Bullish Divergence at Support","REVERSAL","L","price LL, taker CVD HL at support",["1h","5m"]),
("VOLUME_FLOW","CVD Absorption (Delta up, price flat)","ACCUMULATION","L","aggressive buy delta rises while price holds support (absorption)",["5m","1h"]),
("VOLUME_FLOW","Volume Climax Capitulation Reversal","REVERSAL","B","volume >=3x avg capitulation bar at extreme, close back off low",["1h","4h"]),
("VOLUME_FLOW","Effort vs Result (VSA No Demand/Supply)","REVERSAL","B","high volume with no price progress at resistance=supply; low-volume dip in uptrend=no demand selloff",["1h","4h"]),
("VOLUME_FLOW","Upthrust / Downthrust after Range","FALSE_BREAK","B","spring/upthrust beyond range edge closing back inside on volume",["1h","4h"]),
("VOLUME_FLOW","Accumulation/Distribution Line Trend Confirmation","TREND","L","A/D rising with price breakout, dip holds",["1h","4h"]),
("VOLUME_FLOW","Money Flow Index Extremes in Range","RANGE","B","MFI<20 bounce/MFI>80 fade at boundaries",["1h","4h"]),
("VOLUME_FLOW","Chaikin Money Flow Zero Cross Trend","TREND","B","CMF crosses zero with price trend alignment",["1h","4h"]),
("VOLUME_FLOW","Volume Spike Breakout of Base","BREAKOUT","L","base breakout volume >=2x 20-bar average",["1h","4h","1d"]),
("VOLUME_FLOW","Dry-Up Pullback (Declining Volume in Base)","CONTINUATION","L","pullback volume contracts bar by bar into breakout trigger",["1h","4h"]),
("VOLUME_FLOW","Gap-and-Go Volume Continuation","TREND","L","gap/breakout bar with climax volume, next close continuation (no-chase rule)",["1d","4h"]),
# PRICE_ACTION_SMC
("PRICE_ACTION_SMC","ICT Order Block Entry (Displacement Origin)","TREND_PULLBACK","L","down-candle block before strong displacement up; enter on mitigation retest",["1h","4h","5m"]),
("PRICE_ACTION_SMC","ICT Fair Value Gap Entry","TREND_PULLBACK","L","mitigate 50% of FVG in displacement direction",["5m","1h","4h"]),
("PRICE_ACTION_SMC","ICT Liquidity Raid + Market Structure Shift","REVERSAL","B","raid of equal highs/lows then MSS displacement opposite, entry on retrace",["1h","4h"]),
("PRICE_ACTION_SMC","ICT Breaker Block Reclaim","REVERSAL","B","breakdown through support zone creates breaker; retest from below flips",["1h","4h"]),
("PRICE_ACTION_SMC","ICT Mitigation Block (Internal Shift Origin)","STRUCTURE","B","own mitigation after raid+internal shift, enter at block",["1h","4h"]),
("PRICE_ACTION_SMC","ICT Inversion FVG Flip","REVERSAL","B","IFVG crossed/closed through then retested as new polarity zone",["1h","4h"]),
("PRICE_ACTION_SMC","ICT Turtle Soup (Fakeout of 20d Range)","REVERSAL","B","false break of 20-day high/low closing back inside",["1d","4h"]),
("PRICE_ACTION_SMC","ICT Judas Swing (Intraday False Move)","INTRADAY","B","early session false move beyond midnight open then displacement true direction",["5m","1h"]),
("PRICE_ACTION_SMC","ICT Kill Zone Displacement Entry","SESSION","B","no entry outside London/NY kill-zone windows; only displacement setups inside",["5m","1h"]),
("PRICE_ACTION_SMC","ICT AMD: Accumulation-Manipulation-Distribution","SESSION_STRUCTURE","B","phase-labelled session day: range->false move->expansion; trade expansion only",["1h","5m"]),
("PRICE_ACTION_SMC","Inducement Trap Fade","REVERSAL","B","minor inducement swing traps breakout traders, displacement opposite",["1h","4h"]),
("PRICE_ACTION_SMC","Displacement + Follow-Through Continuation","TREND","L","large displacement candle through structure + FVG/OB left behind, enter retrace",["1h","4h"]),
("PRICE_ACTION_SMC","Internal BOS Pullback in External Trend","TREND_PULLBACK","L","internal break against pullback within external uptrend, long the resumption",["1h","5m"]),
("PRICE_ACTION_SMC","External Liquidity Draw (HTF Target)","TREND","L","trend entry aimed at nearest untouched HTF liquidity pool (measured target)",["1d","4h"]),
("PRICE_ACTION_SMC","Equal Highs Raid Short-Setup (Long-Only Exit Signal)","REVERSAL","S","equal highs swept, MSS down: ADAN long-only uses as EXIT/avoid-long signal",["4h","1d"]),
("PRICE_ACTION_SMC","Unicorn Setup (OB+FVG Overlap)","TREND_PULLBACK","L","order block and FVG overlap zone in trend, mitigation entry",["1h","4h"]),
("PRICE_ACTION_SMC","Volume Imbalance / Buy-Side Imbalance","MICRO","L","candle closed above prior high by margin (buy imbalance) continuation",["5m","1h"]),
("PRICE_ACTION_SMC","Opening Gap 9AM ICT Continuation","INTRADAY","L","NY open gap direction + displacement, enter retrace (crypto: session-open proxy)",["5m","1h"]),
("PRICE_ACTION_SMC","Stop Hunt of Asia Range in London","INTRADAY","B","Asia range swept at London open then reversal displacement",["5m","1h"]),
("PRICE_ACTION_SMC","PDH/PDL Raid Reversal","INTRADAY","B","raid of prior day high/low with MSS back inside",["1h","4h"]),
("PRICE_ACTION_SMC","Rejection Block (Failed OB) Flip","REVERSAL","B","rejection block: OB failed once, second test with displacement flips",["1h","4h"]),
("PRICE_ACTION_SMC","SMT Divergence (BTC vs ETH Corr Asset)","DIVERGENCE","B","BTC sweeps low, ETH does not (SMT) — requires second asset data",["1h","4h"]),
("PRICE_ACTION_SMC","Liquidity Void Traversal","TREND","L","price moves fast through thin-volume zone to opposing liquidity (node-to-pool)",["1h","5m"]),
("PRICE_ACTION_SMC","Draw on Liquidity via Fibonacci Levels (External Range)","TREND","B","entry targeting external fib extension liquidity draw levels",["4h","1d"]),
# MULTITIMEFRAME_SESSION
("MULTITIMEFRAME_SESSION","Elder Triple Screen (1d bias / 1h wave / 5m trigger)","MULTI_TF","L","daily EMA/MACD up, 1h oscillator pullback/sold, 5m break of micro high",["5m","1h","1d"]),
("MULTITIMEFRAME_SESSION","HTF Bias + LTF SR Trigger","MULTI_TF","L","4h/1d uptrend, 1h support bounce trigger, 5m execution",["5m","1h","4h"]),
("MULTITIMEFRAME_SESSION","HTF Supply/Demand + LTF CHoCH Entry","MULTI_TF","L","HTF zone confluence, LTF structure shift confirms",["5m","1h","4h"]),
("MULTITIMEFRAME_SESSION","Daily Trend, 4H Pullback, 1H Alligator Entry","MULTI_TF","L","three-timeframe alignment cascade",["1h","4h","1d"]),
("MULTITIMEFRAME_SESSION","London Open Range Breakout (LORB)","SESSION","B","break of first-hour London range in direction of daily bias",["5m","1h"]),
("MULTITIMEFRAME_SESSION","New York Session Momentum Continuation","SESSION","L","NY open displacement in HTF direction, retrace entry",["5m","1h"]),
("MULTITIMEFRAME_SESSION","Asia Range Fade (Low Volatility Session)","SESSION_RANGE","B","fade Asia range extremes during low-vol session, exit at mid/close",["5m","1h"]),
("MULTITIMEFRAME_SESSION","Weekend Low-Volatility Range Fade","RANGE","B","weekend compression range fade (crypto trades 24/7, volume filter)",["1h","4h"]),
("MULTITIMEFRAME_SESSION","Session Open Drive Continuation","INTRADAY","L","strong open drive with volume, shallow pullback continuation",["5m","1h"]),
("MULTITIMEFRAME_SESSION","Multi-TF EMA Alignment Pullback (All TFs Up)","MULTI_TF","L","5m/1h/4h/1d EMA50 alignment, entry 5m dip to EMA20",["5m","1h","4h","1d"]),
("MULTITIMEFRAME_SESSION","HTF Fibonacci + LTF Pin Confluence","MULTI_TF","L","daily fib zone, 1h pin bar trigger",["1h","1d"]),
("MULTITIMEFRAME_SESSION","Higher TF Range, Lower TF Breakout Trade","MULTI_TF","B","1d range boundaries traded on 1h break/retest",["1h","1d"]),
("MULTITIMEFRAME_SESSION","Time-of-Day Volatility Window Momentum","SESSION","B","only trade high-volatility hour windows (measured on TRAIN), direction = HTF bias",["1h","5m"]),
("MULTITIMEFRAME_SESSION","Weekly Bias / Daily Pullback / Hourly Trigger","MULTI_TF","L","W bias proxy via 1d EMA200 regime",["1d","4h","1h"]),
("MULTITIMEFRAME_SESSION","Fibonacci Time + Price Confluence MTF","MULTI_TF","L","HTF fib price zone reached in LTF fib time window",["4h","1h","1d"]),
("MULTITIMEFRAME_SESSION","Relative Strength BTC vs Market Proxy Rotation","CROSS_ASSET","L","BTC outperforming measured crypto index proxy while HTF up (multi-asset stage)",["1d","4h"]),
# MEAN_REVERSION
("MEAN_REVERSION","Z-Score Band Reversion (50-bar)","RANGE","B","|z|>2 stretch in range regime, fade toward mean",["1h","4h"]),
("MEAN_REVERSION","Ornstein-Uhlenbeck Band Fade","RANGE","B","OU half-life estimated causally; fade band breaches, target mean",["1h","4h"]),
("MEAN_REVERSION","Variance Ratio Regime Fade","RANGE","B","VR<1 mean-reverting regime: fade extremes; VR>1 disable fades",["1h","4h","1d"]),
("MEAN_REVERSION","RSI+Bollinger Double Extreme Fade","RANGE","B","RSI extreme AND BB extreme simultaneously at boundary",["1h","4h"]),
("MEAN_REVERSION","VWAP Deviation Fade (Statistical)","INTRADAY","B","fade >2.5 sigma VWAP deviations in flat days",["5m","1h"]),
("MEAN_REVERSION","Hurst Exponent Regime Switch","REGIME_SWITCH","B","H<0.5 fade extremes; H>0.5 switch to trend systems",["1d","4h"]),
("MEAN_REVERSION","Half-Life Short Momentum Fade","MEAN_REV","B","micro stretch vs 5-bar mean reverts (captures shortest horizon)",["5m"]),
("MEAN_REVERSION","Range Position Fade (Close at Range Edge)","RANGE","B","close position percentile >95/<5 of 100-bar range in range regime",["1h","4h"]),
("MEAN_REVERSION","Mean Reversion After Liquidity Sweep (already GEOM, statistical sizing)","RANGE","B","sweep magnitude in ATR units triggers fade sized by sweep depth",["1h","4h"]),
("MEAN_REVERSION","Volatility-Risk Premium Fade (VIX-proxy crypto vol spike)","VOL_SHOCK","B","realized vol spike >95pctile + capitulation candle, partial fade",["1h","4h"]),
("MEAN_REVERSION","Gap Fill (Session/Weekend-proxy Gaps)","MEAN_REV","B","large 1h gap vs rolling range, fade toward gap origin",["1h"]),
("MEAN_REVERSION","Pullback Depth Distribution Fade (Fib statistical entry)","TREND_PULLBACK","L","entry probability by measured fib depth histogram of past similar legs (empirical)",["4h","1d"]),
# DERIVATIVES_MICRO (data NOT in current spot dataset)
("DERIVATIVES_MICRO","Funding Rate Contrarian Squeeze Long","DERIV_SQUEEZE","L","funding < -0.03% (8h) + OI rising + bullish displacement",["1h","4h"]),
("DERIVATIVES_MICRO","Funding Rate Crowded Long Exit/Short Bias","DERIV_CROWD","S","funding > +0.05% crowded longs, fade bounces (ADAN: exit signal)",["1h","4h"]),
("DERIVATIVES_MICRO","Open Interest Breakout Confirmation","BREAKOUT","L","price breakout + OI expansion confirms (vs price-only falsebreak)",["1h","4h"]),
("DERIVATIVES_MICRO","OI Divergence Blow-Off Top","REVERSAL","S","price highs with falling OI = exhaustion",["1h","4h"]),
("DERIVATIVES_MICRO","Liquidation Cascade Buy Climax","CAPITULATION","L","liquidation volume spike +selling climax close off lows",["5m","1h"]),
("DERIVATIVES_MICRO","Basis Premium Fade","DERIV_BASIS","B","perp premium > threshold bps fades toward basis zero",["1h"]),
("DERIVATIVES_MICRO","Taker Buy/Sell Ratio Momentum","ORDERFLOW","L","taker buy ratio >0.6 sustained with CVD confirmation",["5m","1h"]),
("DERIVATIVES_MICRO","Delta Absorption at Support","ORDERFLOW","L","sell delta absorbed at level, delta flips, price holds",["5m","1h"]),
("DERIVATIVES_MICRO","OI Reset Continuation (Trend Cleanse)","TREND","L","OI flushes negative while HTF trend intact, re-accumulation trigger",["4h","1d"]),
("DERIVATIVES_MICRO","Funding Normalization Continuation","TREND","B","after squeeze funding returns to ~0 in trend direction: continuation entry",["1h","4h"]),
("DERIVATIVES_MICRO","Long/Short Account Ratio Extremes Fade","CONTRARIAN","B","retail ratio extremes fade (needs exchange account-ratio series)",["1h"]),
("DERIVATIVES_MICRO","Premium Index Mean Reversion","DERIV_BASIS","B","perp premium zscore extremes fade to zero",["5m","1h"]),
# CLASSIC_SCHOOLS
("CLASSIC_SCHOOLS","Wyckoff Accumulation Schematic Long (Phases A-E)","ACCUMULATION","L","spring/shakeout at range low, SOS break of creek, entry on BU/back-up",["1d","4h"]),
("CLASSIC_SCHOOLS","Wyckoff Distribution Schematic Short/Exit","DISTRIBUTION","S","upthrust after climax, break of last point of supply",["1d","4h"]),
("CLASSIC_SCHOOLS","VSA No Demand Pullback in Uptrend","PULLBACK","L","low volume down-bars in uptrend (no demand to sell), entry at support",["1h","4h"]),
("CLASSIC_SCHOOLS","VSA Selling Climax Reversal","REVERSAL","L","climactic volume + wide spread down closing off low in downtrend base",["1h","4h"]),
("CLASSIC_SCHOOLS","Dow Theory Primary Trend Ride","PRIMARY_TREND","L","HH/HL on daily closes + volume expansion on advances",["1d"]),
("CLASSIC_SCHOOLS","Elliott Impulse Wave Pullback (Heuristic Labels)","WAVE","L","5-wave impulse labels by pivot structure, wave-4 fib pullback entry (subjective, flag low-confidence)",["1d","4h"]),
("CLASSIC_SCHOOLS","Gann Swing + Time Angle Confluence","CYCLICAL","B","price reaches Gann angle/time cluster from major pivot",["1d"]),
("CLASSIC_SCHOOLS","Japanese Candlestick Sake/Legend Patterns (Shooting Star at Top etc.)","REVERSAL","B","classic single patterns at extremes (covered by CANDLE family, classical rule set)",["1d","4h"]),
("CLASSIC_SCHOOLS","Murphy Intermarket Confirmation (Bond/USD Proxy)","INTERMARKET","B","risk-on proxy trend confirms crypto long bias (multi-asset stage)",["1d"]),
("CLASSIC_SCHOOLS","Relative Strength Line Breakout vs Index","ROTATION","L","BTC RS line vs index proxy breaks highs while price consolidates",["1d"]),
("CLASSIC_SCHOOLS","Seasonality / Calendar Window (Empirical TRAIN only)","CALENDAR","B","month/weekday effect measured TRAIN-only, used as prior not standalone trigger",["1d"]),
("CLASSIC_SCHOOLS","Volume Spread Analysis Effort-No-Result at Support","REVERSAL","L","large volume down effort, no downward result at support = absorption",["1h","4h"]),
]

# ---------------- strategies ----------------
strategies = []
for i, (famk, name, regime, direction, rule, tfs) in enumerate(STRATS, 1):
    f = FAM[famk]
    strategies.append({
        "id": f"S{i:03d}", "name": name, "family": famk, "regime": regime,
        "direction": direction, "timeframes": tfs,
        "chart_objects": f["objects"], "causal_rule": rule,
        "trigger_expr": rule,
        "invalidation_sl": f["sl"], "target_tp": f["tp"],
        "features_to_compute": f["feats"],
        "required_data": (["futures_funding_oi_liquidations","taker_flow"] if famk=="DERIVATIVES_MICRO"
                          else ["ohlcv_5m_1h_4h_1d","volume"] + (["second_asset"] if "SMT" in name or "Relative Strength BTC" in name else [])),
        "integration_stage": ("FEATURES_ONLY" if famk in ("VOLATILITY_BANDS",) and "GARCH" in name else "FEATURES_THEN_CANDIDATE"),
        "source_type": "named",
        "implementation_status": "catalogued_not_yet_detected",
    })
assert len(strategies) >= 200, len(strategies)

# ---------------- patterns (named primitives x causal templates) ----------------
# (name, category, direction, applicable timeframes)
PATTERNS = []
def pat(name, cat, direction, tfs): PATTERNS.append((name, cat, direction, tfs))
# single-bar candlesticks (classic set)
for n in ["Doji","Dragonfly Doji","Gravestone Doji","Long-Legged Doji","Rickshaw Man","Hammer","Inverted Hammer",
          "Shooting Star","Hanging Man","Marubozu Bullish","Marubozu Bearish","Closing Marubozu","Long Line",
          "Short Line","Spinning Top","High Wave","Belt Hold Bullish","Belt Hold Bearish","Takuri Line"]:
    pat(n, "CANDLE_1", "B", ["5m","1h","4h","1d"])
# two-bar
for n in ["Engulfing Bullish","Engulfing Bearish","Harami Bullish","Harami Bearish","Harami Cross Bullish","Harami Cross Bearish",
          "Piercing Line","Dark Cloud Cover","Thrusting","In-Neck","On-Neck","Counterattack Bullish","Counterattack Bearish",
          "Tweezer Tops","Tweezer Bottoms","Separating Lines Bullish","Separating Lines Bearish","Matching Low","Matching High",
          "Upside Gap Two Crows","Kicking Bullish","Kicking Bearish","Concealing Baby Swallow","Stick Sandwich"]:
    pat(n, "CANDLE_2", "B", ["5m","1h","4h","1d"])
# three/multi-bar
for n in ["Morning Star","Evening Star","Morning Doji Star","Evening Doji Star","Three White Soldiers",
          "Three Black Crows","Identical Three Crows","Advance Block","Abandoned Baby Bullish","Abandoned Baby Bearish",
          "Three Inside Up","Three Inside Down","Three Outside Up","Three Outside Down","Three Line Strike Bullish",
          "Three Line Strike Bearish","Three Stars in the South","Three Stars in the North","Hikkake","Modified Hikkake",
          "Homing Pigeon","Ladder Bottom","Rise Three Methods Bullish","Fall Three Methods Bearish",
          "Upside Gap Three Methods","Downside Gap Three Methods","Breakaway Bullish","Breakaway Bearish",
          "Stalled Pattern Bullish","Stalled Pattern Bearish","Unique Three River","Tristar Bullish","Tristar Bearish"]:
    pat(n, "CANDLE_3PLUS", "B", ["1h","4h","1d"])
# chart patterns (reversal / continuation / bilateral)
for n in ["Double Bottom","Double Top","Triple Bottom","Triple Top","Inverse Head and Shoulders","Head and Shoulders",
          "Ascending Triangle","Descending Triangle","Symmetrical Triangle","Bull Flag","Bear Flag","Bull Pennant","Bear Pennant",
          "Falling Wedge","Rising Wedge","Rectangle","Cup and Handle","Rounded Bottom","Rounded Top","Diamond Bottom","Diamond Top",
          "Broadening Top","Broadening Bottom","V-Bottom","V-Top","Island Reversal","Saucer with Handle","Coil Base","Box Range"]:
    pat(n, "CHART", "B", ["1h","4h","1d"])
# harmonics
for n in ["Gartley Bullish","Gartley Bearish","Bat Bullish","Bat Bearish","Butterfly Bullish","Butterfly Bearish",
          "Crab Bullish","Crab Bearish","Shark Bullish","Shark Bearish","Cypher Bullish","Cypher Bearish",
          "Deep Crab Bullish","Alternate Bat Bullish","Five-O Bullish","Three Drives Bullish","Three Drives Bearish"]:
    pat(n, "HARMONIC", "B", ["1h","4h","1d"])
# structure / price-action primitives
for n in ["BOS Bullish","BOS Bearish","CHoCH Bullish","CHoCH Bearish","Liquidity Sweep Low","Liquidity Sweep High",
          "Fair Value Gap Bullish","Fair Value Gap Bearish","Order Block Bullish","Order Block Bearish","Breaker Block Bullish",
          "Breaker Block Bearish","Mitigation Block","Inversion FVG","Inside Bar","Outside Bar","NR7 Compression",
          "Pin Bar at Support","Pin Bar at Resistance","Engulfing at Fibonacci","Morning Star at Support","False Breakout Fade",
          "Support Flip Retest","Resistance Flip Retest","Equal Highs Raid","Equal Lows Raid","Premium Zone Rejection","Discount Zone Rejection"]:
    pat(n, "STRUCTURE", "B", ["5m","1h","4h"])

CONFIRMATIONS = ["close_beyond_trigger", "wick_touch_then_close_back", "close_plus_volume_z2"]
LOOKBACKS = ["standard", "extended"]
patterns = []
for name, cat, direction, tfs in PATTERNS:
    for tf in tfs:
        for conf in CONFIRMATIONS:
            for lb in LOOKBACKS:
                patterns.append({
                    "pattern_id": f"P{len(patterns)+1:05d}",
                    "base_pattern": name, "category": cat, "direction": direction,
                    "timeframe": tf, "confirmation": conf, "lookback": lb,
                    "causal_detection": "only bars closed at or before decision time; pivot-based patterns use confirmed pivots (lag k)",
                    "status": "template_spec_not_yet_detected",
                })
assert len(PATTERNS) >= 120, len(PATTERNS)
assert len(patterns) >= 2000, len(patterns)

def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (",".join(r[k]) if isinstance(r.get(k), list) else r.get(k)) for k in fields})

(HERE / "catalog_strategies.json").write_text(json.dumps(
    {"dataset_name": "ADAN_Strategies_Catalog_v1", "causality_rule":
     "All detections use closed bars only; fractal pivots confirmed after k-bar lag; "
     "Williams lines unshifted at evaluation time; long-only execution filter applied by ADAN PortfolioManager.",
     "n_strategies": len(strategies), "strategies": strategies}, indent=1, ensure_ascii=False), encoding="utf-8")
write_csv(HERE / "catalog_strategies.csv", strategies,
          ["id","name","family","regime","direction","timeframes","chart_objects","causal_rule","invalidation_sl","target_tp","features_to_compute","required_data","integration_stage","implementation_status"])
(HERE / "catalog_patterns.json").write_text(json.dumps(
    {"dataset_name": "ADAN_Pattern_Templates_v1",
     "note": "Templates = named_pattern x timeframe x confirmation x lookback. Detection code not yet implemented per template.",
     "n_base_named_patterns": len(PATTERNS), "n_templates": len(patterns), "patterns": patterns}, indent=1, ensure_ascii=False), encoding="utf-8")
write_csv(HERE / "catalog_patterns.csv", patterns,
          ["pattern_id","base_pattern","category","direction","timeframe","confirmation","lookback","causal_detection","status"])

print(f"strategies={len(strategies)} base_patterns={len(PATTERNS)} pattern_templates={len(patterns)}")
