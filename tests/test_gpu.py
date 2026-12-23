"""GPU-only checks (run on Kaggle; skipped elsewhere): fp16 autocast and torch.compile are faithful.

Speed optimizations must not change the math. These compare the optimized path against the plain
eager path on the same weights and the same batch, with tolerances that fit fp16 rounding.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tinygpt.config import load_config
from tinygpt.model import GPT

pytestmark = pytest.mark.gpu


def _model_and_batch(seed: int = 0, **model_kw):
    cfg = load_config("configs/base.yaml").model
    cfg = replace(cfg, attn_impl="sdpa", **model_kw)
    torch.manual_seed(seed)
    model = GPT(cfg).cuda().train()
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, cfg.vocab_size, (8, cfg.seq_len), generator=g).cuda()
    y = torch.randint(0, cfg.vocab_size, (8, cfg.seq_len), generator=g).cuda()
    return model, x, y


FP16_LOSS_SCALE = 2.0**14  # as in training: fp16 gradients underflow without loss scaling


def _loss_and_grad(fwd, model, x, y, dtype):
    """Loss and the flattened fp32 gradient (for fp16: scaled loss, then unscaled gradient)."""
    scale = FP16_LOSS_SCALE if dtype is not None else 1.0
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        _, loss = fwd(x, y)
    (loss * scale).backward()
    flat = torch.cat([p.grad.reshape(-1).float() for p in model.parameters()]) / scale
    return loss.item(), flat


def _cosine(a, b) -> float:
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def test_fp16_autocast_matches_fp32():
    model, x, y = _model_and_batch()
    l32, g32 = _loss_and_grad(model, model, x, y, None)
    l16, g16 = _loss_and_grad(model, model, x, y, torch.float16)
    cos, ratio = _cosine(g16, g32), g16.norm().item() / g32.norm().item()
    print(
        f"fp16 vs fp32: loss {l16:.5f} / {l32:.5f}, grad cosine {cos:.6f}, norm ratio {ratio:.4f}"
    )
    assert abs(l16 - l32) / l32 < 5e-3
    assert cos > 0.99 and abs(ratio - 1) < 0.05


def test_torch_compile_matches_eager():
    if torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile needs compute capability >= 7.0")
    model, x, y = _model_and_batch()
    _, g32 = _loss_and_grad(model, model, x, y, None)  # the fp32 "truth"
    le, ge = _loss_and_grad(model, model, x, y, torch.float16)
    lc, gc = _loss_and_grad(torch.compile(model), model, x, y, torch.float16)
    c_eager, c_comp = _cosine(ge, g32), _cosine(gc, g32)
    print(f"loss eager {le:.5f} compiled {lc:.5f} | cosine to fp32: eager {c_eager:.6f} "
          f"compiled {c_comp:.6f} | eager vs compiled {_cosine(ge, gc):.6f}")  # fmt: skip
    assert abs(lc - le) / le < 5e-3
    # compile reorders fp16 arithmetic, so it need not equal eager bit for bit; what matters is
    # that it is no less faithful to the fp32 gradient than eager fp16 is.
    assert c_comp > c_eager - 0.005
    assert _cosine(ge, gc) > 0.99


def test_compiled_training_step_reduces_loss():
    if torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile needs compute capability >= 7.0")
    from tinygpt.optim import AdamW, LossScaler, split_decay_groups

    model, x, y = _model_and_batch()
    opt = AdamW(split_decay_groups(model, 0.1, 3e-3), lr=3e-3, betas=(0.9, 0.95), eps=1e-8)
    scaler = LossScaler(enabled=True)
    fwd = torch.compile(model)
    losses = []
    for _ in range(15):  # overfit one batch: the loss must fall, with no skipped steps
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = fwd(x, y)
        scaler.scale_loss(loss).backward()
        _, ok = scaler.unscale_and_clip(model.parameters(), 1.0)
        if ok:
            opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 1.0
    assert scaler.skipped_steps == 0


# ---- Muon (Phase 6) --------------------------------------------------------------------------


def test_fp16_newton_schulz_on_the_gpu_matches_fp32():
    from tinygpt.optim import newton_schulz

    g = torch.randn(384, 1024, generator=torch.Generator().manual_seed(0)).cuda()
    ref, low = newton_schulz(g), newton_schulz(g, dtype=torch.float16)
    cos = _cosine(low.flatten(), ref.flatten())
    print(f"fp16 vs fp32 Newton-Schulz on the GPU: cosine {cos:.6f}")
    assert cos > 0.9999  # the T4 has fp16 tensor cores but no bf16: fp16 is what Muon can use


def test_muon_foreach_matches_the_loop_on_the_gpu():
    from tinygpt.config import OptimConfig
    from tinygpt.optim import build_optimizer

    def stepped(foreach: bool):
        model, _, _ = _model_and_batch()
        cfg = OptimConfig(name="muon", foreach=foreach, lr=3e-3, muon_lr=0.02)
        opt = build_optimizer(model, cfg)
        g = torch.Generator(device="cuda").manual_seed(1)
        for _ in range(3):
            for p in model.parameters():
                p.grad = torch.randn(p.shape, generator=g, device="cuda")
            opt.step()
        return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    a, b = stepped(False), stepped(True)
    print(f"Muon loop vs foreach on the GPU: max abs diff {(a - b).abs().max().item():.2e}")
    assert torch.allclose(a, b, atol=1e-4)


def test_muon_training_step_reduces_loss_with_fp16_and_compile():
    if torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile needs compute capability >= 7.0")
    from tinygpt.config import OptimConfig
    from tinygpt.optim import LossScaler, build_optimizer

    model, x, y = _model_and_batch()
    cfg = OptimConfig(name="muon", foreach=True, lr=3e-3, muon_lr=0.02, muon_ns_dtype="fp16")
    opt = build_optimizer(model, cfg)
    scaler = LossScaler(enabled=True)
    fwd = torch.compile(model)
    losses = []
    for _ in range(15):  # overfit one batch with fp16 autocast, loss scaling and fp16 Newton-Schulz
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = fwd(x, y)
        scaler.scale_loss(loss).backward()
        _, ok = scaler.unscale_and_clip(model.parameters(), 1.0)
        if ok:
            opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    print(f"Muon fp16 overfit: loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < losses[0] - 1.0
    assert scaler.skipped_steps == 0


# ---- Mixture of experts (Phase 7) ------------------------------------------------------------


def _moe_counts(model):
    """Expert loads + dropped assignments counted by the forward passes since the last call."""
    moes = model.moe_layers()
    out = torch.stack([torch.cat([m.load, m.dropped.reshape(1)]) for m in moes]).clone()
    for m in moes:
        m.load.zero_()
        m.dropped.zero_()
    return out


def test_moe_fp16_and_compile_match_eager():
    if torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile needs compute capability >= 7.0")
    model, x, y = _model_and_batch(mlp="moe", ffn_dim=None)
    _, g32 = _loss_and_grad(model, model, x, y, None)  # the fp32 "truth"
    c32 = _moe_counts(model)
    le, ge = _loss_and_grad(model, model, x, y, torch.float16)
    ce = _moe_counts(model)
    lc, gc = _loss_and_grad(torch.compile(model), model, x, y, torch.float16)
    cc = _moe_counts(model)
    print(f"loss eager {le:.5f} compiled {lc:.5f} | cosine to fp32: eager {_cosine(ge, g32):.6f} "
          f"compiled {_cosine(gc, g32):.6f} | eager vs compiled {_cosine(ge, gc):.6f}")  # fmt: skip

    def busiest(c):  # busiest expert's load / fair share, worst layer
        return float((c[:, :-1].max(1).values / c[:, :-1].mean(1)).max())

    print(f"assignments {int(c32[:, :-1].sum())} | dropped fp32 {int(c32[:, -1].sum())} "
          f"eager {int(ce[:, -1].sum())} compiled {int(cc[:, -1].sum())} | busiest / fair share: "
          f"eager {busiest(ce):.2f} compiled {busiest(cc):.2f}")  # fmt: skip
    assert cc.sum() > 0  # the in-place counters really run inside the compiled graph
    assert torch.allclose(ce, cc, rtol=0.02, atol=2)  # same routing, give or take rounding flips
    assert abs(lc - le) / le < 5e-3
    assert _cosine(gc, g32) > _cosine(ge, g32) - 0.005
    assert _cosine(ge, gc) > 0.98 and _cosine(ge, g32) > 0.95


def test_moe_training_step_reduces_loss_with_muon_fp16_and_compile():
    if torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile needs compute capability >= 7.0")
    from tinygpt.config import OptimConfig
    from tinygpt.optim import LossScaler, build_optimizer

    model, x, y = _model_and_batch(mlp="moe", ffn_dim=None)
    cfg = OptimConfig(name="muon", foreach=True, lr=3e-3, muon_lr=0.02, muon_ns_dtype="fp16")
    opt = build_optimizer(model, cfg)
    scaler = LossScaler(enabled=True)
    fwd = torch.compile(model)
    losses = []
    for _ in range(15):  # as the trainer does it: step, then one load-balancing bias step
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = fwd(x, y)
        scaler.scale_loss(loss).backward()
        _, ok = scaler.unscale_and_clip(model.parameters(), 1.0)
        if ok:
            opt.step()
        opt.zero_grad(set_to_none=True)
        model.balance_moe()
        losses.append(loss.item())
    print(f"MoE + Muon fp16 overfit: loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < losses[0] - 1.0
    assert scaler.skipped_steps == 0
    assert any(m.bias.abs().max() > 0 for m in model.moe_layers())  # the balancer ran


def test_packed_sft_batch_matches_eager_under_fp16_and_compile():
    """SFT's extra inputs (segment ids, masked targets) go through compile and fp16 faithfully, and
    inside the compiled model a conversation still gets the logits it would get alone."""
    if torch.cuda.get_device_capability() < (7, 0):
        pytest.skip("torch.compile needs compute capability >= 7.0")
    model, x, y = _model_and_batch()
    t = x.shape[1]
    seg = torch.zeros_like(x)
    for k, (a, b) in enumerate([(0, t // 4), (t // 4, t // 2), (t // 2, 7 * t // 8)], start=1):
        seg[:, a:b] = k  # three conversations per row, then padding
    keep = (torch.rand(x.shape, generator=torch.Generator().manual_seed(1)) < 0.5).cuda()
    y = torch.where(keep & (seg > 0), y, torch.full_like(y, -100))  # train on about half of them

    compiled = torch.compile(model)

    def eager_fwd(a, b):
        return model(a, b, segment_ids=seg)

    def comp_fwd(a, b):
        return compiled(a, b, segment_ids=seg)

    _, g32 = _loss_and_grad(eager_fwd, model, x, y, None)  # the fp32 "truth"
    le, ge = _loss_and_grad(eager_fwd, model, x, y, torch.float16)
    lc, gc = _loss_and_grad(comp_fwd, model, x, y, torch.float16)
    print(f"packed batch: loss eager {le:.5f} compiled {lc:.5f} | cosine to fp32: eager "
          f"{_cosine(ge, g32):.6f} compiled {_cosine(gc, g32):.6f}")  # fmt: skip
    assert abs(lc - le) / le < 5e-3
    assert _cosine(gc, g32) > _cosine(ge, g32) - 0.005 and _cosine(ge, gc) > 0.98

    model.eval()
    with torch.no_grad():
        packed, _ = compiled(x, segment_ids=seg)
        a, b = t // 4, t // 2  # the second conversation, which RoPE must treat as starting at 0
        alone, _ = model(x[:, a:b])
    assert torch.allclose(packed[:, a:b], alone, atol=2e-3)
