import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parents[1]


def _load_launcher():
    spec = importlib.util.spec_from_file_location("launch_asset_run", ROOT / "scripts" / "launch_asset_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_btc_h40_active_floor_and_quantile_bounds():
    source = (ROOT / "scripts" / "launch_asset_run.py").read_text()
    import ast
    assignments = [node for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "_SLTP"
                           for target in node.targets)]
    assert len(assignments) == 1
    assert ast.literal_eval(assignments[0].value)["BTCUSDT"] == {
        "tp_lo": "0.0135", "tp_hi": "0.0222", "sl_hi": "0.0235",
    }
    assert "MFE p50/p75/p90 = 0.5813% / 1.2018% / 2.2131%" in source
    assert "|MAE| p50/p75/p90 = 0.5932% / 1.2400% / 2.3436%" in source
    assert '"BTCUSDT": "0.060"' not in source
