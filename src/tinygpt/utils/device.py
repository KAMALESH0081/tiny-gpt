"""Pick a device and the best numeric precision it supports.

Why this matters for this project (docs/SETUP.md, "Hardware reality"):
  * GTX 1060 (Pascal, compute capability 6.1): no bf16, no tensor cores, and Triton (the
    torch.compile GPU backend) requires capability >= 7.0 → fp16 AMP + eager mode only.
  * Tesla T4 (Turing, 7.5, Kaggle/Colab): fp16 tensor cores, no native bf16 → fp16 AMP
    with loss scaling; torch.compile works.
  * Ampere+ (8.0+): bf16 → no loss scaling needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    name: str
    capability: tuple[int, int] | None  # CUDA compute capability, None for CPU/MPS
    supports_bf16: bool
    supports_compile: bool
    precision: str  # resolved: "fp32" | "fp16" | "bf16"

    @property
    def amp_dtype(self) -> torch.dtype | None:
        """dtype for torch.autocast, or None when running in full fp32."""
        return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.precision)

    @property
    def needs_loss_scaling(self) -> bool:
        # fp16 has a tiny exponent range: small gradients underflow to 0 unless the loss is
        # multiplied by a large factor before backward (Micikevicius et al., 2018).
        return self.precision == "fp16"


def maybe_compile(model: torch.nn.Module, compile_flag: bool, mode: str, info: DeviceInfo):
    """``torch.compile(model)`` when asked for and supported (Triton needs capability >= 7.0)."""
    if not (compile_flag and info.supports_compile):
        return model
    return torch.compile(model, mode=None if mode == "default" else mode)


def resolve_device(device: str = "auto", precision: str = "auto") -> DeviceInfo:
    """Turn config strings (``train.device`` / ``train.precision``) into a DeviceInfo."""
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dev = torch.device(device)

    if dev.type == "cuda":
        cap = torch.cuda.get_device_capability(dev)
        name = torch.cuda.get_device_name(dev)
        bf16 = cap >= (8, 0)  # native bf16 from Ampere on
        compile_ok = cap >= (7, 0)  # Triton minimum
        best = "bf16" if bf16 else "fp16"
    else:
        cap, name, bf16, compile_ok = None, dev.type, dev.type == "cpu", dev.type == "cpu"
        best = "fp32"  # CPU/MPS runs are for tests and debugging: keep numerics exact

    resolved = best if precision == "auto" else precision
    if resolved == "bf16" and not bf16:
        raise ValueError(f"{name} does not support bf16; use precision=fp16 or auto")
    if resolved == "fp16" and dev.type != "cuda":
        raise ValueError("fp16 AMP is only supported on CUDA in this project")
    return DeviceInfo(dev, name, cap, bf16, compile_ok, resolved)
