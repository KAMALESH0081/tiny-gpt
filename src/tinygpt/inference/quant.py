"""Weight-only int8 quantization, written from scratch (Phase 11).

Generation is limited by how fast the weights can be read from memory, not by arithmetic: every
new token touches every weight once. Storing the weights as int8 instead of fp32/fp16 makes the
model 4x/2x smaller, which is what lets a bigger model fit in a phone, a laptop or a small GPU.

How: every row of a weight matrix (one *output channel*) gets its own scale,
    scale = max|w_row| / 127,      q = round(w / scale)  in [-127, 127],      w ~ q * scale
("symmetric per-channel absmax"; the survey is Gholami et al. 2021, the LLM version of the idea is
the weight half of LLM.int8, Dettmers et al. 2022). One scale per row keeps a row with small
weights from being crushed by a row with big ones, which one scale per matrix would do.

Because the scale belongs to the output channel, it can be applied *after* the matrix product:
    y = x @ (q * scale).T = (x @ q.T) * scale
so the int8 matrix is converted to the activation's dtype for the product and the result scaled.
In plain PyTorch the conversion is an extra pass over the weights, so this saves memory but is not
faster than fp16 (a fused int8 kernel would be; we measure it, scripts/bench_infer.py).

The token embedding is quantized the same way, per vocabulary row. With tied embeddings
(``cfg.tie_embeddings``) the output head shares that very matrix, so the head is a
QuantTiedHead that reads the embedding's int8 weight and scales.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from tinygpt.model import GPT


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w (rows, cols) float -> (q int8 (rows, cols), scale float32 (rows,)), per-row absmax."""
    w = w.detach().float()
    scale = (w.abs().amax(dim=1) / 127).clamp_min(1e-12)  # an all-zero row stays zero
    q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, scale


class QuantLinear(nn.Module):
    """nn.Linear without bias whose weight is int8 with one scale per output row."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)

    @classmethod
    def from_linear(cls, lin: nn.Linear) -> QuantLinear:
        if lin.bias is not None:
            raise ValueError("QuantLinear has no bias (the model has none)")
        return cls(*quantize_rows(lin.weight))

    @property
    def weight(self) -> torch.Tensor:
        """The dequantized float weight (code that reads ``lm_head.weight`` keeps working)."""
        return self.q.float() * self.scale[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.q.to(x.dtype)) * self.scale.to(x.dtype)


class QuantEmbedding(nn.Module):
    """nn.Embedding with int8 rows and one scale per row (per token)."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)

    @property
    def weight(self) -> torch.Tensor:
        return self.q.float() * self.scale[:, None]

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # the output dtype follows the scales, so ``model.half()`` gives fp16 activations
        return self.q[idx].to(self.scale.dtype) * self.scale[idx][..., None]


class QuantTiedHead(nn.Module):
    """The output head of a model with tied embeddings: it *is* the embedding's int8 matrix.

    It holds the embedding module itself instead of copies of its buffers. ``Module.to(device)``
    converts every buffer separately, so two modules that merely shared a tensor would come out
    with two copies on the GPU (measured: 24.5 MB instead of 18.4); one module reached by two
    paths is converted once."""

    def __init__(self, emb: QuantEmbedding):
        super().__init__()
        self.emb = emb

    @property
    def weight(self) -> torch.Tensor:
        return self.emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.emb.q.to(x.dtype)) * self.emb.scale.to(x.dtype)


def quantize_model(model: GPT, embeddings: bool = True) -> GPT:
    """Replace the model's linear layers (and, with ``embeddings``, the token embedding and the
    tied output head) by int8 versions, in place; returns the model. Norms, the MoE router and the
    routed experts' parameters stay float: they are few (norms, router) or not covered (experts,
    which the chosen dense model does not have)."""

    def swap(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if child is model.lm_head:
                continue  # handled below, together with the embedding it may share
            if isinstance(child, nn.Linear) and name != "router":
                setattr(parent, name, QuantLinear.from_linear(child))
            else:
                swap(child)

    swap(model)
    if embeddings:
        q, scale = quantize_rows(model.tok_emb.weight)
        tied = model.lm_head.weight is model.tok_emb.weight
        head = None if tied else QuantLinear.from_linear(model.lm_head)
        model.tok_emb = QuantEmbedding(q, scale)
        model.lm_head = QuantTiedHead(model.tok_emb) if tied else head
    else:
        model.lm_head = QuantLinear.from_linear(model.lm_head)
    return model


def weight_bytes(model: nn.Module) -> int:
    """Bytes of all parameters and buffers, counting a tensor shared by several modules once."""
    seen, total = set(), 0
    for t in [*model.parameters(), *model.buffers()]:
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total
