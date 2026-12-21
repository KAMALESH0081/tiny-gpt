"""Tests for the config system (no torch needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tinygpt.config import (
    Config,
    ConfigError,
    ModelConfig,
    config_to_dict,
    load_config,
    save_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_build_without_file():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.model.ffn_dim == 1024  # 8/3 * 384 = 1024, already a multiple of 64
    assert cfg.model.head_dim == 64


def test_base_yaml_matches_dataclass_defaults():
    # base.yaml documents the defaults; it must not silently drift from the code.
    assert config_to_dict(load_config(CONFIGS / "base.yaml")) == config_to_dict(Config())


def test_extends_and_override_precedence():
    cfg = load_config(CONFIGS / "debug_cpu.yaml", ["model.n_layer=3"])
    assert cfg.model.d_model == 64  # from debug_cpu.yaml
    assert cfg.model.rope_theta == 10_000.0  # inherited from base.yaml
    assert cfg.model.n_layer == 3  # CLI override wins over both files


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="n_layers"):
        load_config(overrides=["model.n_layers=4"])


def test_type_errors_are_reported():
    with pytest.raises(ConfigError, match=r"model\.n_layer"):
        load_config(overrides=["model.n_layer=abc"])
    with pytest.raises(ConfigError, match=r"model\.qk_norm"):
        load_config(overrides=["model.qk_norm=1"])
    with pytest.raises(ConfigError, match="one of"):
        load_config(overrides=["optim.schedule=linear"])


def test_yaml11_scientific_notation_string_becomes_float():
    # PyYAML parses "3e-4" (no dot) as a string; we must still get a float.
    cfg = load_config(overrides=["optim.lr=3e-4"])
    assert cfg.optim.lr == pytest.approx(3e-4)
    assert isinstance(cfg.optim.lr, float)


def test_tuple_field():
    cfg = load_config(overrides=["optim.betas=[0.8, 0.99]"])
    assert cfg.optim.betas == (0.8, 0.99)
    with pytest.raises(ConfigError):
        load_config(overrides=["optim.betas=[0.9]"])


def test_validation_rules():
    with pytest.raises(ConfigError, match="n_kv_head"):
        ModelConfig(n_head=6, n_kv_head=4)
    with pytest.raises(ConfigError, match="divisible"):
        ModelConfig(d_model=100, n_head=6)


def test_cyclic_extends(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ConfigError, match="Cyclic"):
        load_config(tmp_path / "a.yaml")


def test_save_and_reload_roundtrip(tmp_path):
    cfg = load_config(CONFIGS / "debug_cpu.yaml", ["optim.lr=1e-3"])
    save_config(cfg, tmp_path / "run" / "config.yaml")
    again = load_config(tmp_path / "run" / "config.yaml")
    assert config_to_dict(again) == config_to_dict(cfg)


def test_param_estimate_default_is_about_19m():
    n = ModelConfig().num_params_estimate()
    assert 18e6 < n < 20e6
