"""Activation checkpointing and compile-mode flags (Phase 5): same math, less memory."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tinygpt.config import ConfigError, load_config  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.utils.device import DeviceInfo, maybe_compile  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_checkpointed_blocks_give_identical_loss_and_gradients():
    cfg = load_config(CONFIGS / "debug_cpu.yaml").model
    torch.manual_seed(0)
    plain = GPT(cfg)
    ckpt = GPT(replace(cfg, checkpoint_blocks=True))
    ckpt.load_state_dict(plain.state_dict())
    ids = torch.randint(0, cfg.vocab_size, (2, 64))
    tgt = torch.randint(0, cfg.vocab_size, (2, 64))
    _, l1 = plain(ids, tgt)
    _, l2 = ckpt(ids, tgt)
    l1.backward()
    l2.backward()
    assert torch.equal(l1, l2)
    for (name, a), b in zip(plain.named_parameters(), ckpt.parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-6), name


def test_checkpointing_is_skipped_for_cached_decoding_and_eval():
    cfg = replace(load_config(CONFIGS / "debug_cpu.yaml").model, checkpoint_blocks=True)
    model = GPT(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    cache = model.new_cache(1)
    with torch.no_grad():
        logits, _ = model(ids, cache=cache)
    assert logits.shape[1] == 10 and cache.length == 10


def test_checkpointing_works_together_with_chunked_loss():
    cfg = load_config(CONFIGS / "debug_cpu.yaml").model
    torch.manual_seed(0)
    plain = GPT(cfg)
    both = GPT(replace(cfg, checkpoint_blocks=True, ce_chunk_tokens=40))
    both.load_state_dict(plain.state_dict())
    ids = torch.randint(0, cfg.vocab_size, (2, 64))
    tgt = torch.randint(0, cfg.vocab_size, (2, 64))
    (la,), (lb,) = [plain(ids, tgt)[1:], both(ids, tgt)[1:]]
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-5)
    for a, b in zip(plain.parameters(), both.parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-5)


def test_maybe_compile_respects_flag_and_hardware():
    m = torch.nn.Linear(2, 2)
    cpu = DeviceInfo(torch.device("cpu"), "cpu", None, True, True, "fp32")
    pascal = DeviceInfo(torch.device("cuda"), "GTX 1060", (6, 1), False, False, "fp16")
    assert maybe_compile(m, False, "default", cpu) is m  # not requested
    assert maybe_compile(m, True, "default", pascal) is m  # Triton cannot run on Pascal


def test_bad_compile_mode_and_negative_chunk_are_rejected():
    with pytest.raises(ConfigError):
        load_config(CONFIGS / "base.yaml", ["train.compile_mode=turbo"])
    with pytest.raises(ConfigError):
        load_config(CONFIGS / "base.yaml", ["model.ce_chunk_tokens=-1"])


def test_base_config_shapes_are_tensor_core_friendly():
    m = load_config(CONFIGS / "base.yaml").model
    for name, v in [("vocab", m.vocab_size), ("d_model", m.d_model), ("ffn", m.ffn_dim),
                    ("head_dim", m.head_dim), ("seq_len", m.seq_len)]:  # fmt: skip
        assert v % 64 == 0, f"{name}={v} should be a multiple of 64 for fp16 tensor cores"
