"""
PATCH: Injection des 16 indicateurs techniques dans NestedStateBuilder
======================================================================

Applique les corrections pour restaurer le flux d'indicateurs:
  StateBuilder (17 features) → NestedStateBuilder (inject 16) → states.parquet → model

Usage:
  PYTHONPATH=src python patch_inject_indicators.py

Avant:  369 features (geometry + ATR seulement)
Après:  385 features (geometry + ATR + 16 indicateurs)
"""

import re
import sys
from pathlib import Path

def apply_patch():
    nested_builder_path = Path("src/adan_trading_bot/data/nested_state_builder.py")
    
    if not nested_builder_path.exists():
        print(f"❌ File not found: {nested_builder_path}")
        return False
    
    with open(nested_builder_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    
    # ─── PATCH 1: Enrichir LivingStateSnapshot ───────────────────────────────
    # Trouver la classe LivingStateSnapshot et ajouter le champ indicators
    
    pattern_dataclass_end = r'(slope_sign_agreement: Optional\[float\] = None)'
    replacement_dataclass = r'''\1

    # NEW (S16+): 16 indicateurs techniques du parquet
    indicators: Optional[dict] = None  # Keys: ema_20_ratio, macdh_12_26_9, rsi_14, etc.'''
    
    if re.search(pattern_dataclass_end, content):
        content = re.sub(pattern_dataclass_end, replacement_dataclass, content)
        print("✅ Patch 1: Champ 'indicators' ajouté à LivingStateSnapshot")
    else:
        print("⚠️  Patch 1: Pattern dataclass non trouvé — vérification manuelle requise")
    
    # ─── PATCH 2: Enrichir la signature snapshot() ────────────────────────────
    # Ajouter indicators_df: Optional[pd.DataFrame] = None
    
    pattern_snapshot_sig = r'def snapshot\(self, i: int,\s+portfolio: Optional\[np\.ndarray\] = None\) -> LivingStateSnapshot:'
    replacement_snapshot_sig = r'''def snapshot(self, i: int,
                 portfolio: Optional[np.ndarray] = None,
                 indicators_df: Optional[pd.DataFrame] = None) -> LivingStateSnapshot:'''
    
    if re.search(pattern_snapshot_sig, content):
        content = re.sub(pattern_snapshot_sig, replacement_snapshot_sig, content)
        print("✅ Patch 2: Signature snapshot() enrichie avec indicators_df")
    else:
        print("⚠️  Patch 2: Pattern snapshot signature non trouvé")
    
    # ─── PATCH 3: Injection des 16 indicateurs ──────────────────────────────
    # Avant le return LivingStateSnapshot, ajouter l'extraction et mapping
    
    injection_code = '''
        # ── Extraction des 16 indicateurs techniques (S16+) ────────────────
        indicators_dict = None
        if indicators_df is not None and i < len(indicators_df):
            INDICATOR_COLS = [
                'ema_20_ratio', 'macdh_12_26_9', 'rsi_14', 'adx_14', 'di_delta',
                'atr_pct', 'bb_percent_b_20_2', 'obv_slope', 'volume_ratio_20',
                'volatility_ratio_14_50', 'fib_ratio', 'price_action', 'vwap_ratio',
                'market_structure', 'bb_width_20_2', 'log_return'
            ]
            try:
                row = indicators_df.iloc[i]
                indicators_dict = {}
                for col in INDICATOR_COLS:
                    if col in row.index:
                        val = float(row[col])
                        if np.isfinite(val):
                            indicators_dict[col] = val
                if not indicators_dict:  # Dict vide → None
                    indicators_dict = None
            except (IndexError, KeyError, ValueError):
                pass  # Barre indisponible ou colonne manquante
'''
    
    # Pattern: localiser le return statement de LivingStateSnapshot
    pattern_return = r'(        shapes_5m_out = shapes_5m if len\(shapes_5m\) == 12 else None\n+)'
    if re.search(pattern_return, content):
        content = re.sub(pattern_return, r'\1' + injection_code + r'\n', content, count=1)
        print("✅ Patch 3: Code d'extraction des 16 indicateurs injecté")
    else:
        print("⚠️  Patch 3: Pattern return LivingStateSnapshot non trouvé")
    
    # ─── PATCH 4: Ajouter indicators= au return ────────────────────────────
    pattern_return_stmt = r'(            timestamp=self\.ts\[i\],.*?)(            integrity_ok=integrity,)'
    # On doit trouver le return exactement
    
    # Approche alternative: localiser et modifier le return LivingStateSnapshot
    if 'indicators=indicators_dict,' not in content:
        # Trouver le dernier champ avant la fermeture du return
        pattern_before_closing = r'(            slope_sign_agreement=accord,)'
        replacement_with_indicators = r'''            slope_sign_agreement=accord,
            indicators=indicators_dict,'''
        
        if re.search(pattern_before_closing, content):
            content = re.sub(pattern_before_closing, replacement_with_indicators, content)
            print("✅ Patch 4: Paramètre 'indicators=' ajouté au return LivingStateSnapshot")
        else:
            print("⚠️  Patch 4: Pattern return closing non trouvé — édition manuelle recommandée")
    
    # ─── PATCH 5: Enrichir build_series() ────────────────────────────────────
    # Ajouter indicators_df: Optional[pd.DataFrame] = None
    
    pattern_build_series_sig = r'def build_series\(self, df: pd\.DataFrame\) -> list\[LivingStateSnapshot\]:'
    replacement_build_series_sig = r'''def build_series(self, df: pd.DataFrame, indicators_df: Optional[pd.DataFrame] = None) -> list[LivingStateSnapshot]:'''
    
    if re.search(pattern_build_series_sig, content):
        content = re.sub(pattern_build_series_sig, replacement_build_series_sig, content)
        print("✅ Patch 5a: Signature build_series() enrichie")
        
        # Trouver le yield/return et y ajouter indicators_df
        pattern_build_series_body = r'(for i in range\(self\.n\):\s+)(yield self\.snapshot\(i, portfolio=portfolio\))'
        replacement_build_series_body = r'\1\2' if 'indicators_df=indicators_df' in content else r'''\1yield self.snapshot(i, portfolio=portfolio, indicators_df=indicators_df)'''
        
        if re.search(pattern_build_series_body, content):
            content = re.sub(pattern_build_series_body, replacement_build_series_body, content)
            print("✅ Patch 5b: Appel snapshot() dans build_series() enrichi avec indicators_df")
    
    # ─── Validation du patch ───────────────────────────────────────────────
    if content == original_content:
        print("⚠️  Aucune modification appliquée — vérification manuelle requise")
        return False
    
    # Sauvegarde
    backup_path = nested_builder_path.with_suffix('.py.backup')
    with open(backup_path, 'w', encoding='utf-8') as f:
        f.write(original_content)
    print(f"📦 Backup créé: {backup_path}")
    
    with open(nested_builder_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Patch appliqué: {nested_builder_path}")
    
    return True

if __name__ == '__main__':
    success = apply_patch()
    sys.exit(0 if success else 1)
