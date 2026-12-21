"""Tests for device selection and seeding (skipped if torch is not installed)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tinygpt.utils.device import resolve_device  # noqa: E402
from tinygpt.utils.repro import seed_everything  # noqa: E402


def test_cpu_resolves_to_fp32():
    info = resolve_device("cpu", "auto")
    assert info.device.type == "cpu"
    assert info.precision == "fp32"
    assert info.amp_dtype is None
    assert not info.needs_loss_scaling


def test_fp16_on_cpu_is_rejected():
    with pytest.raises(ValueError):
        resolve_device("cpu", "fp16")


def test_seed_everything_is_deterministic():
    seed_everything(0)
    a = torch.randn(8)
    seed_everything(0)
    b = torch.randn(8)
    assert torch.equal(a, b)
