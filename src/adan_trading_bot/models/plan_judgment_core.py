"""GATE 7: plan-conditioned System One judgment head.

Z = GroupedRelationalPerception(state(t), plan(t), portfolio(t)).
Query-Slot questions are now about the EXPLICIT candidate plan:
  CHOICE  outcome   : {TP_FIRST, SL_FIRST, TIMEOUT}  -> P(TP before SL) directly
  NOUL    y_win     : P(NET_RETURN > 0 after costs)  (≠ TP_FIRST)
  SCORE   net_return: Huber regression of NET_RETURN in R (clipped to [-3, tp_r])
The legacy LONG/SHORT direction classifier and defective legacy labels are
absent by design. Temperatures are fitted on VAL only, bounded [0.05, 10].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OUTCOMES = ('TP_FIRST', 'SL_FIRST', 'TIMEOUT')
RETURN_CLIP = (-3.0, 6.0)


class PlanJudgmentCore(nn.Module):
    def __init__(self, dim_z=128, dim_slot=32, hidden=128, market=None):
        super().__init__()
        from adan_trading_bot.policy.market_contract import load_market_contract
        # Param additive (éval post-hoc lecture seule) : contrat injecté; défaut = chargé ici (invariant).
        self.market_contract_sha256 = (market if market is not None else load_market_contract()).sha256()
        self.slot_outcome = nn.Parameter(torch.randn(dim_slot) * 0.02)
        self.slot_win = nn.Parameter(torch.randn(dim_slot) * 0.02)
        self.slot_return = nn.Parameter(torch.randn(dim_slot) * 0.02)
        # MAE supervision heads (V2): predict drawdown risk and flags
        self.slot_mae = nn.Parameter(torch.randn(dim_slot) * 0.02)
        self.slot_mae_r = nn.Parameter(torch.randn(dim_slot) * 0.02)
        self.slot_mae_flags = nn.Parameter(torch.randn(dim_slot) * 0.02)
        self.adapter = nn.Linear(dim_z + dim_slot, hidden)
        self.outcome = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, len(OUTCOMES)))
        self.win = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.ret = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # MAE regression heads
        self.mae = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.mae_r = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # MAE flag classification heads (3 binary outputs)
        self.mae_gt_2pct = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.mae_gt_2p5pct = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.mae_gt_3pct = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.register_buffer('temp_outcome', torch.ones(()))
        self.register_buffer('temp_win', torch.ones(()))
        self.register_buffer('calibrated', torch.zeros((), dtype=torch.bool))

    def _fuse(self, z, slot):
        return self.adapter(torch.cat([z, slot.expand(z.shape[0], -1)], dim=-1))

    def forward(self, z):
        logits = {'outcome': self.outcome(self._fuse(z, self.slot_outcome)),
                  'win': self.win(self._fuse(z, self.slot_win)).squeeze(-1),
                  'net_return': self.ret(self._fuse(z, self.slot_return)).squeeze(-1)}
        # MAE supervision outputs
        logits['mae'] = self.mae(self._fuse(z, self.slot_mae)).squeeze(-1)
        logits['mae_r'] = self.mae_r(self._fuse(z, self.slot_mae_r)).squeeze(-1)
        mae_flags_fuse = self._fuse(z, self.slot_mae_flags)
        logits['mae_gt_2pct'] = self.mae_gt_2pct(mae_flags_fuse).squeeze(-1)
        logits['mae_gt_2p5pct'] = self.mae_gt_2p5pct(mae_flags_fuse).squeeze(-1)
        logits['mae_gt_3pct'] = self.mae_gt_3pct(mae_flags_fuse).squeeze(-1)
        return logits

    def calibrated_probabilities(self, logits):
        p_outcome = F.softmax(logits['outcome'] / self.temp_outcome, dim=-1)
        p_win = torch.sigmoid(logits['win'] / self.temp_win)
        return {'p_tp_first': p_outcome[:, 0], 'p_sl_first': p_outcome[:, 1], 'p_timeout': p_outcome[:, 2],
                'p_win': p_win, 'expected_net_return_r': logits['net_return']}


def plan_losses(logits, targets, outcome_weight=1.0, win_weight=1.0, return_weight=0.25,
                 mae_weight=0.5, mae_r_weight=0.5, mae_flags_weight=0.3,
                 mae_r_clip=None, crash_flag_weight=None, crash_pos_weight=None,
                 crash_policy='legacy_absolute', crash_pos_weights=None):
    """Proper scoring rules: CE + multiclass Brier, BCE + Brier, Huber on R + MAE supervision.
    
    Loss = outcome + win + return + MAE_supervision
    where MAE_supervision = (MAE_regr + MAE_R_regr + flag_predictions)

    MANDAT v5 "réveil anti-chute" (2026-11-04, opt-in, défauts = comportement v4):
    * mae_r_clip: cible MAE_R clippée à [0, mae_r_clip] (SmoothL1 intact) — les
      queues lourdes (MAE_R > 3R) forçaient la solution moyenne-plate
      (prédictions std 0.25 sur cible std 1.61).
    * crash_flag_weight: le BCE du FLAG_MAE_GT_2P5PCT (la CHUTE) sort de la
      moyenne des flags et reçoit son propre poids.
    * crash_pos_weight: BCEWithLogits(..., pos_weight=w) sur le crash pour
      pénaliser les faux négatifs (w calculé auto depuis TRAIN dans le trainer).
    """
    # Primary outcomes (TP_FIRST, SL_FIRST, TIMEOUT)
    p = F.softmax(logits['outcome'], dim=-1)
    onehot = F.one_hot(targets['outcome'], len(OUTCOMES)).float()
    ce = F.cross_entropy(logits['outcome'], targets['outcome'])
    brier_outcome = ((p - onehot) ** 2).sum(-1).mean()
    
    # Win classification
    pw = torch.sigmoid(logits['win'])
    bce = F.binary_cross_entropy_with_logits(logits['win'], targets['win'])
    brier_win = ((pw - targets['win']) ** 2).mean()
    
    # Return regression
    huber = F.smooth_l1_loss(logits['net_return'], targets['net_return'].clamp(*RETURN_CLIP))
    
    # MAE supervision: regression on MAE and MAE_R
    mae_loss = 0.0
    mae_r_loss = 0.0
    mae_flags_loss = 0.0
    crash_loss = 0.0
    crash_term = 0.0
    
    if 'mae' in targets:
        # MAE regression (absolute value of max adverse excursion)
        mae_loss = F.smooth_l1_loss(logits['mae'], targets['mae'])
        
        # MAE_R regression (MAE in risk multiples), cible clippée optionnelle
        mae_r_target = targets['mae_r'].clamp(0.0, float(mae_r_clip)) \
            if mae_r_clip is not None and float(mae_r_clip) > 0 else targets['mae_r']
        mae_r_loss = F.smooth_l1_loss(logits['mae_r'], mae_r_target)
        
        # Binary classification on MAE thresholds
        loss_2pct = F.binary_cross_entropy_with_logits(
            logits['mae_gt_2pct'], targets['mae_gt_2pct'].float())
        pw_kwargs = ({'pos_weight': crash_pos_weight} if crash_pos_weight is not None else {})
        crash_loss = F.binary_cross_entropy_with_logits(
            logits['mae_gt_2p5pct'], targets['mae_gt_2p5pct'].float(), **pw_kwargs)
        loss_3pct = F.binary_cross_entropy_with_logits(
            logits['mae_gt_3pct'], targets['mae_gt_3pct'].float())
        # Le crash (CHUTE vers le SL) part dans SON terme quand crash_flag_weight>0
        if crash_flag_weight is not None and crash_flag_weight > 0:
            if crash_policy == 'relative_slfrac':
                # v6B-R (feu vert 2026-11-05): cibles REMAPPÉES par le trainer
                #   head 'mae_gt_2pct'  ← FLAG_MAE_SLFRAC_GT_050 (= MAE_TRADE_R >= 0.50, PW auto TRAIN)
                #   head 'mae_gt_3pct'  ← FLAG_MAE_SLFRAC_GT_075 (= MAE_TRADE_R >= 0.75, PW auto TRAIN)
                #   head 'mae_gt_2p5pct' ← flag ABSOLU 2.5% = DIAGNOSTIC SEUL (plain BCE dans la
                #     moyenne des flags ; JAMAIS dans la loss crash dédiée — interdit v6B-R)
                crash_term = float(crash_flag_weight) * 0.5 * (
                    F.binary_cross_entropy_with_logits(
                        logits['mae_gt_2pct'], targets['mae_gt_2pct'].float(),
                        pos_weight=(torch.as_tensor(crash_pos_weights[0], dtype=logits['mae_gt_2pct'].dtype,
                                                    device=logits['mae_gt_2pct'].device)
                                    if crash_pos_weights is not None else None))
                    + F.binary_cross_entropy_with_logits(
                        logits['mae_gt_3pct'], targets['mae_gt_3pct'].float(),
                        pos_weight=(torch.as_tensor(crash_pos_weights[1], dtype=logits['mae_gt_3pct'].dtype,
                                                    device=logits['mae_gt_3pct'].device)
                                    if crash_pos_weights is not None else None)))
                mae_flags_loss = crash_loss          # seul le diagnostic absolu reste supervisé ici
            else:
                mae_flags_loss = (loss_2pct + loss_3pct) / 2.0
                crash_term = float(crash_flag_weight) * crash_loss
        else:
            mae_flags_loss = (loss_2pct + crash_loss + loss_3pct) / 3.0
    
    total = (outcome_weight * (ce + brier_outcome) + 
             win_weight * (bce + brier_win) + 
             return_weight * huber +
             mae_weight * mae_loss +
             mae_r_weight * mae_r_loss +
             mae_flags_weight * mae_flags_loss +
             crash_term)
    
    metrics = {
        'ce_outcome': ce.item(), 
        'brier_outcome': brier_outcome.item(), 
        'bce_win': bce.item(),
        'brier_win': brier_win.item(), 
        'huber_return': huber.item()
    }
    
    if 'mae' in targets:
        metrics.update({
            'mae_loss': mae_loss.item() if isinstance(mae_loss, torch.Tensor) else mae_loss,
            'mae_r_loss': mae_r_loss.item() if isinstance(mae_r_loss, torch.Tensor) else mae_r_loss,
            'mae_flags_loss': mae_flags_loss.item() if isinstance(mae_flags_loss, torch.Tensor) else mae_flags_loss,
            'crash_loss': crash_loss.item() if isinstance(crash_loss, torch.Tensor) else crash_loss,
        })
    
    return total, metrics
