"""Phase 5: FLOPs/MFU accounting and the benchmark harness (CPU, tiny configs)."""

import importlib.util
from pathlib import Path

import pytest

from tinygpt.config import ModelConfig, load_config
from tinygpt.utils.perf import flops_per_token, mfu, peak_tflops


def test_flops_per_token_matches_hand_count():
    cfg = ModelConfig(vocab_size=512, seq_len=64, d_model=64, n_layer=2, n_head=4, n_kv_head=2)
    n = cfg.num_params_estimate()  # tied: the embedding is the LM head, counted once
    assert flops_per_token(cfg) == 6 * n + 12 * 2 * 64 * 64


def test_untied_embedding_lookup_is_not_a_matmul():
    tied = ModelConfig(vocab_size=512, seq_len=64, d_model=64, n_layer=2, n_head=4, n_kv_head=2)
    untied = ModelConfig(
        vocab_size=512, seq_len=64, d_model=64, n_layer=2, n_head=4, n_kv_head=2,
        tie_embeddings=False,
    )  # fmt: skip
    # untied adds a V*d head matrix but its input embedding is only a lookup: same matmul params
    assert flops_per_token(untied) == flops_per_token(tied)


def test_base_config_flops_in_expected_range():
    cfg = load_config("configs/base.yaml").model
    assert 140e6 < flops_per_token(cfg) < 160e6  # ~151 MFLOPs/token for the 18.9M model


def test_mfu_and_peak_lookup():
    cfg = ModelConfig()
    assert peak_tflops("Tesla T4") == 65.0
    assert peak_tflops("Some CPU") is None
    assert mfu(1000.0, cfg, "cpu") is None
    t4 = mfu(46_000.0, cfg, "Tesla T4")
    assert 0.09 < t4 < 0.13  # the measured baseline run: ~10-11% MFU on one T4
    assert mfu(46_000.0, cfg, "Tesla T4", n_devices=2) == pytest.approx(t4 / 2)


def _load_bench():
    path = Path(__file__).resolve().parents[1] / "scripts" / "bench.py"
    spec = importlib.util.spec_from_file_location("bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_runs_on_cpu_and_reports_phases():
    bench = _load_bench()
    cfg = load_config("configs/debug_cpu.yaml")
    r = bench.run_variant(cfg, steps=2, warmup=1)
    assert r["tokens_per_sec"] > 0 and r["mfu"] is None  # no peak known for CPU
    assert set(r["phase_pct"]) == {"forward", "backward", "allreduce", "clip", "optimizer"}
    assert r["phase_pct"]["allreduce"] == 0 and r["world_size"] == 1
    assert 99 < sum(r["phase_pct"].values()) < 101
    assert "tok/s" in bench.fmt_row("x", r)
