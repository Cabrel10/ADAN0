"""ADAN Discrete Environment — PPO sur action discrète (plan_i ou HOLD).

Environnement Gym épisodique (1 step = 1 décision) pour entraîner un agent PPO
à sélectionner parmi N plans scorés par System-One, ou à s'abstenir (HOLD).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces


class ADANDiscreteEnv(gym.Env):
    """Environnement RL discret pour sélection de plans."""
    
    metadata = {"render.modes": []}
    
    def __init__(
        self,
        states_path: str | Path,
        plans_path: str | Path,
        system_one_checkpoint: str | Path,
        n_plans_per_state: int = 5,
        seed: Optional[int] = None,
    ):
        """
        Args:
            states_path: Chemin states.parquet
            plans_path: Chemin plans.parquet
            system_one_checkpoint: Checkpoint System-One (.pt)
            n_plans_per_state: Nombre de plans candidats par état
            seed: Seed aléatoire
        """
        super().__init__()
        
        self.states_path = Path(states_path)
        self.plans_path = Path(plans_path)
        self.system_one_checkpoint = Path(system_one_checkpoint)
        self.n_plans = n_plans_per_state
        self.rng = np.random.default_rng(seed)
        
        # Charger données
        self._load_data()
        
        # Charger System-One
        self._load_system_one()
        
        # Espace observation
        # Dict: state_features (369,), plan_scores (N, 4), context (5,)
        self.observation_space = spaces.Dict({
            "state_features": spaces.Box(-np.inf, np.inf, shape=(369,), dtype=np.float32),
            "plan_scores": spaces.Box(0.0, 1.0, shape=(self.n_plans, 4), dtype=np.float32),
            "context": spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32),
        })
        
        # Espace action : 0..N-1 = plan_i, N = HOLD
        self.action_space = spaces.Discrete(self.n_plans + 1)
        
        self.current_state_idx = 0
        self.current_plans = []
    
    def _load_data(self):
        """Charge states et plans."""
        self.states = pd.read_parquet(self.states_path)
        self.plans = pd.read_parquet(self.plans_path)
        
        # Grouper plans par state_id
        self.plans_by_state = self.plans.groupby("state_id")
        self.state_ids = list(self.plans_by_state.groups.keys())
        
        print(f"Loaded {len(self.states):,} states, {len(self.plans):,} plans")
        print(f"Unique states with plans: {len(self.state_ids):,}")
    
    def _load_system_one(self):
        """Charge System-One en eval mode."""
        import sys
        sys.path.insert(0, str(Path(__file__).parents[3] / "src"))
        
        from adan_trading_bot.models.grouped_perception import build_layout, GroupedRelationalPerception
        from adan_trading_bot.models.plan_judgment_core import PlanJudgmentCore
        from adan_trading_bot.features.feature_registry import get_feature_registry
        from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
        from adan_trading_bot.features.relation_graph import RelationGraph
        from adan_trading_bot.policy.market_contract import load_market_contract
        
        # Build layout
        reg = get_feature_registry()
        contract = FeatureAvailabilityContract(reg)
        layout = build_layout(contract.eligible_names(), contract)
        graph = RelationGraph(reg)
        
        # Load checkpoint
        ckpt = torch.load(self.system_one_checkpoint, map_location="cpu", weights_only=False)
        
        # Rebuild model (layout, graph, availability_contract)
        z_dim = 128
        self.perception = GroupedRelationalPerception(layout, graph, contract, z_dim=z_dim)
        self.core = PlanJudgmentCore(dim_z=z_dim)
        
        self.perception.load_state_dict(ckpt["perception"], strict=False)
        self.core.load_state_dict(ckpt["core"], strict=False)
        
        self.perception.eval()
        self.core.eval()
        
        self.layout = layout
        self.market = load_market_contract()
        
        print(f"System-One loaded from {self.system_one_checkpoint.name}")
    
    def reset(self) -> Dict[str, np.ndarray]:
        """Reset: tirer un état aléatoire."""
        # Tirer state_id
        state_id = self.rng.choice(self.state_ids)
        self.current_state_idx = self.states[self.states["state_id"] == state_id].index[0]
        
        # Plans pour cet état
        state_plans = self.plans_by_state.get_group(state_id)
        
        # Tirer N plans aléatoires
        if len(state_plans) > self.n_plans:
            self.current_plans = state_plans.sample(self.n_plans, random_state=self.rng.integers(0, 2**31)).to_dict("records")
        else:
            self.current_plans = state_plans.to_dict("records")
            # Pad si nécessaire
            while len(self.current_plans) < self.n_plans:
                self.current_plans.append(self.current_plans[0])
        
        # Construire observation
        obs = self._build_observation()
        
        return obs
    
    def _build_observation(self) -> Dict[str, np.ndarray]:
        """Construit observation: state features + plan scores."""
        # State features
        state_row = self.states.iloc[self.current_state_idx]
        state_features = np.array([state_row[name] for name in self.layout.names], dtype=np.float32)
        
        # Plan scores (forward System-One)
        plan_scores = self._score_plans()
        
        # Context (dummy pour l'instant)
        context = np.zeros(5, dtype=np.float32)
        
        return {
            "state_features": state_features,
            "plan_scores": plan_scores,
            "context": context,
        }
    
    def _score_plans(self) -> np.ndarray:
        """Score plans avec System-One."""
        from adan_trading_bot.models.grouped_perception import encode_state, encode_plan
        
        state_row = self.states.iloc[self.current_state_idx]
        named_state = {n: float(state_row[n]) for n in self.layout.names}
        enc = encode_state(self.layout, named_state)
        
        # Normaliser
        raw_tensors = {g: torch.tensor(v, dtype=torch.float32).unsqueeze(0) for g, v in enc.items()}
        norm_tensors = self.perception.norm(raw_tensors)
        
        # Répéter pour N plans
        rep_tensors = {g: v.repeat(self.n_plans, *([1] * (v.ndim - 1))) for g, v in norm_tensors.items()}
        
        # Encoder plans
        plan_vecs, port_vecs = [], []
        for plan_dict in self.current_plans:
            p_clean = {k: float(plan_dict[k]) if k != "direction" else str(plan_dict[k]) 
                      for k in ("direction", "sl_pct", "tp_r", "horizon", "sl_min_bound", "sl_max_bound")}
            import json
            port_ctx = json.loads(plan_dict["portfolio_context_json"])
            pv, qv = encode_plan(p_clean, port_ctx, self.market)
            plan_vecs.append(pv)
            port_vecs.append(qv)
        
        plan_t = torch.tensor(np.stack(plan_vecs), dtype=torch.float32)
        port_t = torch.tensor(np.stack(port_vecs), dtype=torch.float32)
        
        # Forward
        with torch.no_grad():
            z = self.perception(rep_tensors["bar"], rep_tensors["seq"], rep_tensors["c1h"], rep_tensors["c4h"], plan_t, port_t)
            logits = self.core(z)
            probs = self.core.calibrated_probabilities(logits)
        
        # Scores: [p_tp, p_sl, p_timeout, expected_net_r]
        scores = np.stack([
            probs["p_tp_first"].numpy(),
            probs["p_sl_first"].numpy(),
            probs["p_timeout"].numpy(),
            probs["expected_net_return_r"].numpy(),
        ], axis=1)
        
        return scores.astype(np.float32)
    
    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """Execute action et retourne reward."""
        HOLD_ACTION = self.n_plans
        
        if action == HOLD_ACTION:
            reward = 0.0
            info = {"action": "HOLD", "plan_id": None, "outcome": None}
        else:
            plan = self.current_plans[action]
            reward = float(plan["NET_RETURN"])
            info = {
                "action": f"PLAN_{action}",
                "plan_id": plan["plan_id"],
                "outcome": "TP" if plan["Y_TP_FIRST"] else ("SL" if plan["Y_SL_FIRST"] else "TIMEOUT"),
                "net_r": reward,
            }
        
        # Terminal (1 step épisode)
        done = True
        
        # Next obs
        obs = self.reset()
        
        return obs, reward, done, info


# ============================================================================
# SMOKE TEST
# ============================================================================

if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    repo = Path(__file__).parents[3]
    sys.path.insert(0, str(repo / "src"))
    
    env = ADANDiscreteEnv(
        states_path=repo / "data/plan_dataset/val_v2_stride7/states.parquet",
        plans_path=repo / "data/plan_dataset/val_v2_stride7/plans.parquet",
        system_one_checkpoint=repo / "models/plan_system_one_v2_long/cascade_seed1729/best_calibrated.pt",
        n_plans_per_state=5,
        seed=42,
    )
    
    print("\n" + "="*70)
    print("SMOKE TEST ADAN DISCRETE ENV")
    print("="*70)
    
    # Test reset
    obs = env.reset()
    print(f"\n✅ Reset OK")
    print(f"   state_features: {obs['state_features'].shape}")
    print(f"   plan_scores: {obs['plan_scores'].shape}")
    print(f"   context: {obs['context'].shape}")
    
    # Test 10 steps
    rewards = []
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        rewards.append(reward)
        print(f"   Step {i+1}: action={info['action']}, reward={reward:.4f}, outcome={info.get('outcome','N/A')}")
    
    print(f"\n✅ 10 steps OK")
    print(f"   Mean reward: {np.mean(rewards):.4f}R")
    print(f"   Std reward: {np.std(rewards):.4f}R")
    print(f"   NaN count: {np.isnan(rewards).sum()}")
    
    print("\n✅ Tous les tests passent")
