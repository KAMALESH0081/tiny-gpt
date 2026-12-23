"""Data-parallel training helpers (Phase 5): our own gradient averaging on torch.distributed.

Data parallelism: every GPU holds a full copy of the model, runs forward+backward on its own
slice of the global batch, then the gradients are summed across GPUs so every copy takes the
identical optimizer step. We write this ourselves (instead of wrapping the model in
DistributedDataParallel) because for a model this small it is only a few lines, and it keeps
gradient accumulation, loss scaling and the "same trajectory on any number of GPUs" guarantee
easy to see:

  * ``grad_accum_steps`` is the number of micro-batches per optimizer step across ALL ranks.
    Each rank runs ``grad_accum_steps / world_size`` of them, and every loss is divided by the
    *global* count, so a plain SUM over ranks equals the single-GPU gradient (DECISIONS.md D-012).
  * One all-reduce per optimizer step (not per micro-batch) over one flattened buffer, so the
    fixed latency is paid once. A 19M-parameter fp32 gradient is 76 MB, a few ms over PCIe.
  * The all-reduce runs BEFORE unscale/clip, so every rank sees identical gradients, computes
    the identical norm, takes the identical skip-or-step decision and keeps an identical loss
    scale, with no extra synchronisation. If one rank overflowed, inf/nan reaches every rank.

Launch with ``torchrun --standalone --nproc_per_node=N scripts/train.py ...``; without torchrun
(WORLD_SIZE unset) everything here is a no-op and training runs as a single process.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def active(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _wants_cuda(device: str) -> bool:
    return device.startswith("cuda") or (device == "auto" and torch.cuda.is_available())


def init_distributed(device: str = "auto") -> DistContext:
    """Join the process group when launched by torchrun; otherwise a single-process context."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return DistContext()
    rank = int(os.environ["RANK"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    use_cuda = _wants_cuda(device)
    if use_cuda:
        torch.cuda.set_device(local)  # before the first CUDA call, so NCCL binds the right GPU
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    return DistContext(rank, world, local)


def local_device(ctx: DistContext, device: str = "auto") -> str:
    """Device string for this rank: its own GPU when distributed on CUDA, else unchanged."""
    if ctx.active and _wants_cuda(device):
        return f"cuda:{ctx.local_rank}"
    return device


def shutdown_distributed(ctx: DistContext) -> None:
    if ctx.active and dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def broadcast_parameters(module: torch.nn.Module, src: int = 0) -> None:
    """Make every rank start from rank ``src``'s weights (does not rely on identical init)."""
    for t in itertools.chain(module.parameters(), module.buffers()):
        dist.broadcast(t.data, src)


@torch.no_grad()
def all_reduce_grads(params: Iterable[torch.Tensor]) -> None:
    """SUM the gradients of all ranks, in place, with one collective over one flat buffer."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)  # default op is SUM
    offset = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[offset : offset + n].view_as(g))
        offset += n


@torch.no_grad()
def all_reduce_inplace(t: torch.Tensor) -> None:
    """SUM a tensor over all ranks, in place (the MoE expert loads: all ranks need the total)."""
    dist.all_reduce(t)


@torch.no_grad()
def all_reduce_sum(value: float | torch.Tensor, device: torch.device) -> float:
    """Sum a scalar over all ranks (used to average the logged loss)."""
    t = torch.as_tensor(value, dtype=torch.float32, device=device).reshape(1).clone()
    dist.all_reduce(t)
    return float(t.item())


@torch.no_grad()
def any_rank(flag: bool, device: torch.device) -> bool:
    """True on every rank if the flag is True on any rank (all ranks must agree to stop)."""
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)
