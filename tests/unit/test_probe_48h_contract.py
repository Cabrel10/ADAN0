import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts/validation/probe_48h.py"


def _calls(tree, method_name):
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method_name
    ]


def test_probe_loads_runner_and_architecture_from_frozen_source():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    source_builder = (ROOT / "scripts/validation/v3_source.py").read_text(
        encoding="utf-8"
    )
    source_loads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load"
        and len(node.args) == 2
        and isinstance(node.args[1], ast.BinOp)
        and isinstance(node.args[1].left, ast.Name)
        and node.args[1].left.id == "SOURCE"
    ]

    assert len(source_loads) == 3
    assert '"scripts/training/run_ppo_train.py"' in source_builder


def test_probe_measures_critic_without_running_ppo_training():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    optimizer_steps = [
        node
        for node in _calls(tree, "step")
        if isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "optimizer"
    ]

    assert _calls(tree, "predict_values")
    assert _calls(tree, "backward")
    assert not _calls(tree, "learn")
    assert not optimizer_steps


def test_probe_covers_each_timeframe_and_policy_head_gradients():
    source = PROBE.read_text(encoding="utf-8")

    for key in ("5m", "1h", "4h", "s1_plan_scores", "hmm", "oracle"):
        assert f'"{key}"' in source
    assert '"actor_gradients"' in source
    assert '"critic_gradients"' in source
    assert '"future_arena_in_policy_observation"' in source


def test_probe_disables_frozen_package_log_cleanup_before_import():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    guard_index = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "basicConfig"
    )
    build_env_index = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "env" for target in node.targets)
    )

    assert guard_index < build_env_index


def test_launcher_imports_dependencies_instead_of_checking_presence_only():
    launcher = (ROOT / "probe-adan0.sh").read_text(encoding="utf-8")

    assert "importlib.import_module" in launcher
    assert "importlib.metadata" in launcher
    assert "pandas_ta" in launcher
