"""Muon: MomentUm Orthogonalized by Newton-Schulz, written from scratch (Phase 6).

Sources: Keller Jordan et al., 2024, "Muon: An optimizer for hidden layers in neural networks";
Bernstein & Newhouse, 2024, "Old Optimizer, New Norm: An Anthology"; Liu et al. (Moonshot AI),
2025, "Muon is Scalable for LLM Training"; Yang, Simon & Bernstein, 2023, "A Spectral Condition
for Feature Learning".

The idea, in four steps
-----------------------
1. A linear layer is a matrix W (d_out x d_in). SGD-with-momentum hands us a matrix G, the update
   direction. Its singular values (G = U S V^T) are typically very uneven: a few directions carry
   almost all of the update and the rest barely move.
2. Muon replaces G by U V^T: the same singular *directions*, but every singular value set to 1
   (the "orthogonalized" update, or polar factor). Every direction gets the same step size. This
   is steepest descent under the spectral norm (Bernstein & Newhouse), the natural size of a step
   for a linear map, where Adam is steepest descent under a per-coordinate max-norm.
3. An SVD every step would be far too slow, but U V^T can be approximated with matrix products
   only: Newton-Schulz iteration. Scale X0 = G / ||G||_F so every singular value is <= 1, then
   repeat  X <- a X + b (X X^T) X + c (X X^T)^2 X.  Written on the singular values, one step maps
   s -> a s + b s^3 + c s^5, a polynomial that pushes every s towards 1. A handful of steps, run
   on the GPU's tensor cores, costs a tiny fraction of the forward/backward pass.
4. Muon only makes sense for the *hidden* weight matrices (attention and MLP projections). The
   embedding is a lookup table and the norm gains are vectors, so they stay on AdamW (build.py).

The tuned polynomial
--------------------
The textbook iteration (CUBIC below: s -> 1.5 s - 0.5 s^3) converges to exactly 1 but multiplies a
small singular value by only 1.5 per step, so a weak direction takes many steps to catch up. Jordan
tuned (a, b, c) = QUINTIC to make the slope at 0 as steep as possible (3.44): small singular values
grow ~3.4x per step. The price is that the iteration no longer converges to 1 but wobbles inside
about [0.7, 1.2]. Empirically that does not hurt training; 5 steps is the usual choice. A test
here compares both against the exact SVD result so the numbers are not taken on faith.

Details that matter
-------------------
* Momentum is an EMA of the gradient, then Nesterov look-ahead: u = g + beta * (buf - g).
* The orthogonal update has the same size whatever the gradient's size (it is scale invariant), so
  the learning rate alone sets the step. How that step should depend on the matrix SHAPE:
    "spectral": multiply by sqrt(max(1, rows/cols)). This is the spectral condition of Yang et al.
                (the update's spectral norm should grow like sqrt(d_out / d_in)); it is meant to
                make the best learning rate the SAME at every width. Phase 6 tests that claim.
    "rms"     : multiply by 0.2 * sqrt(max(rows, cols)). Moonshot's rule: the update's per-entry
                RMS is then 0.2, like AdamW's, so AdamW's learning rate and weight decay can be
                reused unchanged.
* Weight decay is decoupled, as in AdamW: p <- p * (1 - lr * wd) (Liu et al. found it essential
  for long runs).
* torch.optim.Muon exists, but here it is only a test oracle (tests/test_muon.py).

Two code paths, same math (tests compare them): the readable loop (one matrix at a time) and the
``foreach`` fast path, which stacks all matrices of the same shape into one batched matmul. A
18.9M-parameter model has ~56 matrices in 4 distinct shapes: the loop launches thousands of tiny
kernels per step, the batched path launches a few dozen.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

from tinygpt.optim.base import GroupedOptimizer

# (a, b, c) of  s -> a*s + b*s^3 + c*s^5.  Jordan's tuned values: steepest possible slope at 0.
QUINTIC = (3.4445, -4.7750, 2.0315)
# The classic Newton-Schulz iteration for the polar factor: s -> 1.5*s - 0.5*s^3 (c = 0).
CUBIC = (1.5, -0.5, 0.0)

NS_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def newton_schulz(
    g: torch.Tensor,
    steps: int = 5,
    coefficients: tuple[float, float, float] = QUINTIC,
    dtype: torch.dtype = torch.float32,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate U V^T for G = U S V^T, with matrix products only.

    ``g`` is a matrix (rows, cols) or a stack of them (batch, rows, cols); each matrix is handled
    independently. ``dtype`` is the precision of the iteration (fp16/bf16 run on tensor cores);
    the input is normalised in fp32 and the result is returned in ``g``'s dtype.
    """
    if g.ndim < 2:
        raise ValueError(f"newton_schulz needs a matrix (or a stack of matrices), got {g.ndim}-D")
    a, b, c = coefficients
    x = g.float()
    # Work on the wide orientation (rows <= cols): X X^T is then the SMALL square matrix.
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    # Frobenius norm >= spectral norm, so every singular value is now <= 1: inside the region
    # where the polynomial pushes them up towards 1. clamp(min=eps) keeps a zero matrix at zero.
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    x = x.to(dtype)
    for _ in range(steps):
        gram = x @ x.mT  # X X^T
        poly = b * gram + c * (gram @ gram)  # b A + c A^2, with A = X X^T
        x = a * x + poly @ x
    if transposed:
        x = x.mT
    return x.to(g.dtype)


def update_scale(shape: tuple[int, ...] | torch.Size, mode: str) -> float:
    """Per-matrix multiplier for the orthogonal update (see the module docstring)."""
    rows, cols = shape[-2], shape[-1]
    if mode == "spectral":
        return math.sqrt(max(1.0, rows / cols))
    if mode == "rms":
        return 0.2 * math.sqrt(max(rows, cols))
    raise ValueError(f"unknown Muon scale mode {mode!r} (expected 'spectral' or 'rms')")


class Muon(GroupedOptimizer):
    """Muon for 2-D weight matrices. Give it ONLY hidden matrices (see ``build.py``)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        scale: str = "spectral",
        ns_dtype: torch.dtype = torch.float32,
        coefficients: tuple[float, float, float] = QUINTIC,
        foreach: bool = False,
    ) -> None:
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon handles 2-D weight matrices only, got a {tuple(p.shape)} tensor. "
                        "Embeddings, norm gains and biases belong to AdamW."
                    )
        update_scale((1, 1), scale)  # fail early on a typo in the mode name
        self.momentum, self.nesterov, self.ns_steps = momentum, nesterov, ns_steps
        self.scale, self.ns_dtype, self.coefficients = scale, ns_dtype, coefficients
        self.foreach = foreach

    def _buffer(self, p: torch.Tensor) -> torch.Tensor:
        return self.state.setdefault(p, {"momentum": torch.zeros_like(p)})["momentum"]

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            if self.foreach:
                self._step_foreach(params, lr, wd)
                continue
            for p in params:
                buf = self._buffer(p)
                buf.lerp_(p.grad, 1 - self.momentum)  # buf <- beta*buf + (1-beta)*g
                u = p.grad.lerp(buf, self.momentum) if self.nesterov else buf  # Nesterov
                o = newton_schulz(u, self.ns_steps, self.coefficients, self.ns_dtype)
                if wd:
                    p.mul_(1 - lr * wd)  # decoupled weight decay
                p.add_(o, alpha=-lr * update_scale(p.shape, self.scale))

    def _step_foreach(self, params: list[torch.Tensor], lr: float, wd: float) -> None:
        """The same update as the loop in ``step``, with far fewer kernel launches."""
        grads = [p.grad for p in params]
        bufs = [self._buffer(p) for p in params]
        torch._foreach_lerp_(bufs, grads, 1 - self.momentum)
        updates = torch._foreach_lerp(grads, bufs, self.momentum) if self.nesterov else bufs
        # One batched Newton-Schulz per distinct matrix shape: all equal-shaped matrices (the same
        # projection in every layer) go through the iteration together as a (B, rows, cols) stack.
        buckets: dict[tuple[int, ...], list[int]] = {}
        for i, u in enumerate(updates):
            buckets.setdefault(tuple(u.shape), []).append(i)
        ortho: list[torch.Tensor] = [None] * len(params)  # type: ignore[list-item]
        for shape, idx in buckets.items():
            stack = torch.stack([updates[i] for i in idx])
            done = newton_schulz(stack, self.ns_steps, self.coefficients, self.ns_dtype)
            done = done * update_scale(shape, self.scale)
            for j, i in enumerate(idx):
                ortho[i] = done[j]
        if wd:
            torch._foreach_mul_(params, 1 - lr * wd)
        torch._foreach_add_(params, ortho, alpha=-lr)
