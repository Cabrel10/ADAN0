import ast
from pathlib import Path

from adan_trading_bot.common import config_loader
from adan_trading_bot.common import utils
from adan_trading_bot.common.config import load_config
from adan_trading_bot import main as adan_main


def test_shared_yaml_loader_returns_mapping_for_empty_file(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    assert load_config(config_path) == {}


def test_legacy_consumers_share_the_raw_yaml_loader():
    assert utils.load_config is load_config
    assert adan_main.load_config is load_config


def test_package_import_does_not_run_log_cleanup():
    package_init = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "adan_trading_bot"
        / "__init__.py"
    )
    module = ast.parse(package_init.read_text(encoding="utf-8"))
    top_level = [
        statement
        for statement in module.body
        if not isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        )
    ]

    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setup_log_management"
        for statement in top_level
        for node in ast.walk(statement)
    )


def test_extended_config_loader_delegates_yaml_read_and_resolves_environment(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text("data_dir: ${ADAN_CONFIG_TEST_DIR}\n", encoding="utf-8")
    monkeypatch.setenv("ADAN_CONFIG_TEST_DIR", "/tmp/adan-config-test")
    parsed_paths = []
    parse_yaml = config_loader.load_yaml_config

    def recording_loader(path):
        parsed_paths.append(path)
        return parse_yaml(path)

    monkeypatch.setattr(config_loader, "load_yaml_config", recording_loader)
    config = config_loader.ConfigLoader.load_config(str(config_path))

    assert parsed_paths == [str(config_path)]
    assert config["data_dir"] == "/tmp/adan-config-test"
