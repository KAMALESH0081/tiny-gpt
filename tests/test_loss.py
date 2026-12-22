"""Chunked cross-entropy (Phase 5) must equal the plain loss, in value and in gradient."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from tinygpt.config import load_config  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.model.loss import chunked_cross_entropy  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _reference(h, w, t, z_loss):
    logits = (h @ w.T).float()
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), t.reshape(-1))
    if z_loss > 0:
        loss = loss + z_loss * torch.logsumexp(logits, dim=-1).pow(2).mean()
    return loss


@pytest.mark.parametrize("chunk", [1, 7, 16, 100, 4096])  # includes non-divisors and chunk > N
@pytest.mark.parametrize("z_loss", [0.0, 1e-2])
def test_chunked_loss_and_gradients_match_plain(chunk, z_loss):
    torch.manual_seed(0)
    h = torch.randn(3, 16, 24, requires_grad=True)
    w = torch.randn(50, 24, requires_grad=True)
    t = torch.randint(0, 50, (3, 16))
    ref = _reference(h, w, t, z_loss)
    gh_ref, gw_ref = torch.autograd.grad(ref, (h, w))
    out = chunked_cross_entropy(h, w, t, chunk, z_loss)
    gh, gw = torch.autograd.grad(out, (h, w))
    assert torch.allclose(out, ref, atol=2e-6)
    assert torch.allclose(gh, gh_ref, atol=2e-6) and torch.allclose(gw, gw_ref, atol=2e-6)


def test_no_grad_path_does_not_checkpoint():
    h, w = torch.randn(10, 8), torch.randn(20, 8)
    t = torch.randint(0, 20, (10,))
    with torch.no_grad():
        out = chunked_cross_entropy(h, w, t, 3)
    assert torch.allclose(out, F.cross_entropy(h @ w.T, t), atol=1e-6)


def _tiny_model_cfg(**kw):
    cfg = load_config(CONFIGS / "debug_cpu.yaml").model
    return replace(cfg, **kw)


def test_model_with_chunked_loss_matches_unchunked_training_step():
    torch.manual_seed(0)
    plain = GPT(_tiny_model_cfg(z_loss=1e-2))
    chunked = GPT(_tiny_model_cfg(z_loss=1e-2, ce_chunk_tokens=48))
    chunked.load_state_dict(plain.state_dict())
    ids = torch.randint(0, 512, (2, 64))
    tgt = torch.randint(0, 512, (2, 64))
    _, l1 = plain(ids, tgt)
    logits, l2 = chunked(ids, tgt)
    assert logits is None  # the full logits were never built
    assert torch.allclose(l1, l2, atol=1e-5)
    l1.backward()
    l2.backward()
    for (name, p1), p2 in zip(plain.named_parameters(), chunked.parameters(), strict=True):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), name  # incl. the tied embedding


def test_chunking_is_ignored_without_targets_and_in_last_only_mode():
    cfg = _tiny_model_cfg(ce_chunk_tokens=16)
    model = GPT(cfg).eval()
    ids = torch.randint(0, 512, (1, 20))
    logits, loss = model(ids)
    assert logits.shape == (1, 20, 512) and loss is None
    logits, _ = model(ids, last_only=True)
    assert logits.shape == (1, 1, 512)


def test_eval_loss_has_no_z_term():
    torch.manual_seed(0)
    plain = GPT(_tiny_model_cfg(z_loss=1.0)).eval()
    chunked = GPT(_tiny_model_cfg(z_loss=1.0, ce_chunk_tokens=32)).eval()
    chunked.load_state_dict(plain.state_dict())
    ids = torch.randint(0, 512, (2, 64))
    tgt = ids.roll(-1, 1)
    logits, _ = plain(ids)
    pure_ce = F.cross_entropy(logits.reshape(-1, 512), tgt.reshape(-1))
    _, l_chunked = chunked(ids, tgt)
    assert torch.allclose(l_chunked, pure_ce, atol=1e-5)  # eval reports pure cross-entropy
