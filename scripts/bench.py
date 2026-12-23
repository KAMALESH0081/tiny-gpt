"""Benchmark the training step: tokens/s, MFU, peak memory, and where the time goes.

Runs the real step (forward, backward, unscale+clip, optimizer) on synthetic random tokens, so it
needs no data. Synthetic is fine: the cost of a step does not depend on token values, and the loader
is measured separately (it does ~3M tok/s vs ~45k tok/s for the GPU, so it is not the bottleneck).

Usage:
    python scripts/bench.py configs/base.yaml --steps 20
    python scripts/bench.py configs/base.yaml \\
        --variant mb32:train.micro_batch_size=32,train.grad_accum_steps=2
    python scripts/bench.py configs/base.yaml --profile        # torch.profiler top kernels
    python scripts/bench.py configs/base.yaml --json out.json  # machine-readable results
    torchrun --standalone --nproc_per_node=2 scripts/bench.py configs/base.yaml  # 2 GPUs

Each ``--variant NAME:key=value,key=value`` is benchmarked on top of the base overrides, so one
process produces a whole comparison table.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import time

import torch

from tinygpt.config import Config, load_config
from tinygpt.model import GPT
from tinygpt.optim import LossScaler, build_optimizer
from tinygpt.utils.device import maybe_compile, resolve_device
from tinygpt.utils.dist import (
    DistContext,
    all_reduce_grads,
    all_reduce_inplace,
    broadcast_parameters,
    init_distributed,
    local_device,
    shutdown_distributed,
)
from tinygpt.utils.perf import flops_per_token, mfu
from tinygpt.utils.repro import seed_everything


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _bench(cfg: Config, steps: int, warmup: int, profile: bool, dctx: DistContext) -> dict:
    """Benchmark one config. Returns a dict of measurements (or {'error': ...} on OOM)."""
    seed_everything(cfg.train.seed)
    t, m = cfg.train, cfg.model
    if t.grad_accum_steps % dctx.world_size:
        raise ValueError("train.grad_accum_steps must be divisible by the number of processes")
    local_accum = t.grad_accum_steps // dctx.world_size
    info = resolve_device(local_device(dctx, t.device), t.precision)
    device = info.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        model = GPT(m).to(device)
        is_moe = bool(model.moe_layers())
        if dctx.active:
            broadcast_parameters(model)
        opt = build_optimizer(model, cfg.optim)  # AdamW, or Muon + AdamW with optim.name=muon
        scaler = LossScaler(enabled=info.needs_loss_scaling, foreach=cfg.optim.foreach)
        fwd = maybe_compile(model, t.compile, t.compile_mode, info)
        g = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randint(0, m.vocab_size, (t.micro_batch_size, m.seq_len), generator=g).to(device)
        y = torch.randint(0, m.vocab_size, (t.micro_batch_size, m.seq_len), generator=g).to(device)
        amp = info.amp_dtype
        amp_ctx = lambda: (  # noqa: E731
            torch.autocast(device.type, dtype=amp) if amp else contextlib.nullcontext()
        )
        # Per-phase wall time (synchronised, so each phase is measured on its own).
        phase = {"forward": 0.0, "backward": 0.0, "allreduce": 0.0, "clip": 0.0, "optimizer": 0.0}

        def one_step(timed: bool) -> None:
            for _ in range(local_accum):
                t0 = time.perf_counter()
                with amp_ctx():
                    _, loss = fwd(x, y)
                if timed:
                    _sync(device)
                    t1 = time.perf_counter()
                    phase["forward"] += t1 - t0
                (scaler.scale_loss(loss) / t.grad_accum_steps).backward()
                if timed:
                    _sync(device)
                    phase["backward"] += time.perf_counter() - t1
            t2 = time.perf_counter()
            if dctx.active:
                all_reduce_grads(model.parameters())
                if timed:
                    _sync(device)
                    t2b = time.perf_counter()
                    phase["allreduce"] += t2b - t2
                    t2 = t2b
            _, ok = scaler.unscale_and_clip(model.parameters(), cfg.optim.grad_clip)
            if timed:
                _sync(device)
                t3 = time.perf_counter()
                phase["clip"] += t3 - t2
            else:
                t3 = t2
            if ok:
                opt.step()
            opt.zero_grad(set_to_none=True)
            if is_moe:  # the trainer's load-balancing bias step, counted with the optimizer
                model.balance_moe(all_reduce_inplace if dctx.active else None)
            if timed:
                _sync(device)
                phase["optimizer"] += time.perf_counter() - t3

        t_first = time.perf_counter()
        one_step(False)  # the first step pays for torch.compile and cuBLAS autotune
        _sync(device)
        first_step_s = time.perf_counter() - t_first
        for _ in range(max(warmup - 1, 0)):
            one_step(False)
        _sync(device)

        t0 = time.perf_counter()
        for _ in range(steps):
            one_step(False)
        _sync(device)
        dt = time.perf_counter() - t0

        for _ in range(max(steps // 2, 3)):  # separate pass for the phase breakdown
            one_step(True)
        total = sum(phase.values()) or 1.0

        prof_table = None
        if profile and device.type == "cuda":
            from torch.profiler import ProfilerActivity
            from torch.profiler import profile as torch_profile

            with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    one_step(False)
                _sync(device)
            prof_table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=22)

        tps = steps * cfg.tokens_per_step / dt  # global tokens: all ranks together
        peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
        res = {
            "device": info.name,
            "precision": info.precision,
            "tokens_per_sec": tps,
            "ms_per_step": 1000 * dt / steps,
            "mfu": mfu(tps, m, info.name, n_devices=dctx.world_size),
            "tflops": tps * flops_per_token(m) / 1e12,
            "peak_mem_gb": peak_mem,
            "phase_pct": {k: round(100 * v / total, 1) for k, v in phase.items()},
            "micro_batch": t.micro_batch_size,
            "accum": t.grad_accum_steps,
            "world_size": dctx.world_size,
            "first_step_s": first_step_s,
            "profile": prof_table,
        }  # fmt: skip
        return res
    except torch.OutOfMemoryError:
        return {"error": "OOM", "micro_batch": t.micro_batch_size}


def run_variant(
    cfg: Config, steps: int, warmup: int, profile: bool = False, dctx: DistContext | None = None
) -> dict:
    """Run one benchmark, then release GPU memory so the next variant starts clean."""
    try:
        return _bench(cfg, steps, warmup, profile, dctx or DistContext())
    except (
        Exception
    ) as e:  # a failing variant (say, an unsupported compile mode) must not stop the rest
        msg = f"{type(e).__name__}: {str(e)[:200]}"
        return {"error": msg, "micro_batch": cfg.train.micro_batch_size}
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def fmt_row(name: str, r: dict) -> str:
    if "error" in r:
        return f"{name:<22} {r['error']} (micro_batch={r['micro_batch']})"
    mem = f"{r['peak_mem_gb']:.2f}" if r["peak_mem_gb"] is not None else "-"
    mf = f"{100 * r['mfu']:.1f}%" if r["mfu"] is not None else "-"
    ph = " ".join(f"{k[:3]}={v}%" for k, v in r["phase_pct"].items())
    return (
        f"{name:<22} {r['tokens_per_sec']:>9,.0f} tok/s | {r['ms_per_step']:>7.1f} ms/step "
        f"| MFU {mf:>6} | {r['tflops']:>5.1f} TFLOPS | mem {mem:>5} GB | 1st step "
        f"{r['first_step_s']:.1f}s | {ph}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--variant", action="append", default=[], help="NAME:key=val,key=val")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--profile", action="store_true", help="profile every variant")
    p.add_argument("--profile-only", metavar="NAME", help="profile just this variant")
    p.add_argument("--json")
    args = p.parse_args()
    dctx = init_distributed("auto")

    variants = [("baseline", [])]
    for v in args.variant:
        name, _, ov = v.partition(":")
        variants.append((name, [o for o in ov.split(",") if o]))

    results = {}
    for name, ov in variants:
        cfg = load_config(args.config, args.overrides + ov)
        prof = args.profile or name == args.profile_only
        r = run_variant(cfg, args.steps, args.warmup, prof, dctx)
        results[name] = r
        if dctx.is_main:
            print(fmt_row(f"{name} x{dctx.world_size}", r), flush=True)
            if r.get("profile"):
                print(r["profile"])
    if args.json and dctx.is_main:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    shutdown_distributed(dctx)


if __name__ == "__main__":
    main()
