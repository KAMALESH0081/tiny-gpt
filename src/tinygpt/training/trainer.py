"""The pretraining loop (Phase 4): readable, resumable, config-driven.

One optimizer step =
    for each of grad_accum_steps micro-batches: forward (autocast) → loss/accum → scaled backward
    [data parallel: sum the gradients over all GPUs, one all-reduce]
    unscale + clip gradients (skip the step if fp16 overflowed) → LR schedule → optimizer step
    (AdamW, or Muon for the hidden matrices + AdamW for the rest: Phase 6)
    [mixture of experts: one load-balancing bias step per MoE layer, Phase 7]

Data parallel (Phase 5, docs/DECISIONS.md D-012): launched with torchrun, each rank runs
grad_accum_steps / world_size micro-batches of the SAME global batch, so the optimization is
identical on 1 or N GPUs and a checkpoint resumes on any number of GPUs.

Resume is exact: model, optimizer and scaler state come from the checkpoint, and the loader
restarts at ``step * grad_accum_steps`` (batches are a pure function of (seed, index)).

Supervised fine-tuning (Phase 9) runs through the same loop with ``data.kind: sft``: batches are
packed conversations ``(x, y, segment_ids)`` whose ``y`` is -100 outside the assistant's turns,
weights can start from a pre-trained checkpoint (``train.init_from``), and the loss is averaged
over TARGETS rather than over micro-batches (see the step loop).
"""

from __future__ import annotations

import contextlib
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from tinygpt.config import Config, save_config
from tinygpt.data.loader import PrefetchLoader, TokenShards
from tinygpt.model import GPT
from tinygpt.model.loss import IGNORE_INDEX
from tinygpt.model.moe import summarize_stats
from tinygpt.optim import LossScaler, build_optimizer, lr_at
from tinygpt.posttrain.sft_data import SFTData
from tinygpt.training.checkpoint import (
    find_resume_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from tinygpt.training.logger import MOE_FIELDS, MetricsLogger
from tinygpt.utils.device import maybe_compile, resolve_device
from tinygpt.utils.dist import (
    DistContext,
    all_reduce_grads,
    all_reduce_inplace,
    all_reduce_sum,
    any_rank,
    broadcast_parameters,
    init_distributed,
    local_device,
    shutdown_distributed,
)
from tinygpt.utils.repro import seed_everything


@torch.no_grad()
def evaluate(model, val: TokenShards | SFTData, cfg: Config, device, amp_dtype) -> float:
    """Mean cross-entropy (nats/token) over a fixed set of validation windows
    (``train.eval_steps`` micro-batches; 0 = the whole validation set).

    SFT batches ``(x, y, segment_ids)`` carry very different numbers of trained targets, so the
    mean there is over targets (each batch weighs as many as it holds), not over batches."""
    model.eval()
    total, n = 0.0, 0
    batches = val.eval_batches(
        cfg.train.micro_batch_size, cfg.model.seq_len, cfg.train.eval_steps or None
    )
    for batch in batches:
        x, y, *extra = (t.to(device) for t in batch)
        ctx = (
            torch.autocast(device.type, dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
        )
        with ctx:
            _, loss = model(x, y, segment_ids=extra[0]) if extra else model(x, y)
        weight = int((y != IGNORE_INDEX).sum()) if extra else 1
        total += loss.item() * weight
        n += weight
    model.train()
    return total / max(n, 1)


def train(cfg: Config, data_dir: str | Path | None = None, log: bool = True) -> dict:
    """Run (or resume) training. Returns a summary dict (final step, losses, throughput).

    Under torchrun every rank calls this; only rank 0 logs and writes checkpoints.
    """
    ctx = init_distributed(cfg.train.device)
    try:
        return _train(cfg, data_dir, log and ctx.is_main, ctx)
    finally:
        shutdown_distributed(ctx)


def _train(cfg: Config, data_dir: str | Path | None, log: bool, ctx: DistContext) -> dict:
    t, m = cfg.train, cfg.model
    if t.grad_accum_steps % ctx.world_size:
        raise ValueError(
            f"train.grad_accum_steps={t.grad_accum_steps} must be divisible by the number of "
            f"processes ({ctx.world_size}): each rank runs an equal share of the micro-batches"
        )
    local_accum = t.grad_accum_steps // ctx.world_size
    seed_everything(t.seed)
    info = resolve_device(local_device(ctx, t.device), t.precision)
    device = info.device
    run_dir = Path(t.out_dir) / t.run_name
    if ctx.is_main:
        save_config(cfg, run_dir / "config.yaml")

    is_sft = cfg.data.kind == "sft"
    dataset_cls = SFTData if is_sft else TokenShards
    train_shards = dataset_cls(data_dir or Path(cfg.data.data_dir) / cfg.data.dataset, "train")
    # (an SFT folder has one validation set per source, and no union set)
    val_shards = (
        None if train_shards.meta.get("val_sets") else dataset_cls(train_shards.data_dir, "val")
    )
    if train_shards.meta["vocab_size"] != m.vocab_size:
        raise ValueError(
            f"data was tokenized with vocab_size={train_shards.meta['vocab_size']} "
            f"but model.vocab_size={m.vocab_size}"
        )
    bytes_per_token = train_shards.meta["bytes_per_token"]
    # A mixed dataset (scripts/mix_shards.py) also carries one validation set per source, so the
    # log shows how each source is learned: bits per byte of stories and of web text differ a lot.
    source_vals = {
        name: (
            dataset_cls(train_shards.data_dir, f"val_{name}"),
            train_shards.meta[f"val_{name}"]["bytes_per_token"],
        )
        for name in train_shards.meta.get("val_sets", [])
    }
    # The headline number of a mix weighs each source by the BYTES of its full validation set.
    val_tokens = {n: train_shards.meta[f"val_{n}"]["tokens"] for n in source_vals}
    val_bytes = {n: val_tokens[n] * source_vals[n][1] for n in source_vals}
    val_bytes_total = sum(val_bytes.values())
    val_bytes_per_token = val_bytes_total / max(sum(val_tokens.values()), 1)  # of the whole union

    model = GPT(m).to(device)
    optimizer = build_optimizer(model, cfg.optim)
    # Each group's own peak LR (Muon's matrices and AdamW's embeddings peak at different values).
    # Captured BEFORE a checkpoint is loaded: loading restores the last *scheduled* lr instead.
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    scaler = LossScaler(enabled=info.needs_loss_scaling, foreach=cfg.optim.foreach)

    step = 0
    ckpt_path = find_resume_checkpoint(run_dir)
    if ckpt_path is not None:
        ck = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        if log:
            print(f"resumed from {ckpt_path} at step {step}")
    elif t.init_from:  # fine-tuning: pre-trained weights, but a fresh optimizer and step 0
        if not Path(t.init_from).is_file():
            raise FileNotFoundError(f"train.init_from: no checkpoint at {t.init_from}")
        model.load_state_dict(load_checkpoint(t.init_from, map_location=device)["model"])
        if log:
            print(f"initialised the weights from {t.init_from}")
    if ctx.active:
        broadcast_parameters(model)  # every rank starts from rank 0's weights

    fwd = maybe_compile(model, t.compile, t.compile_mode, info)
    loader = PrefetchLoader(
        train_shards,
        t.micro_batch_size,
        m.seq_len,
        t.seed,
        device,
        start_step=step * t.grad_accum_steps + ctx.rank,  # rank r takes batches r, r+W, r+2W, ...
        stride=ctx.world_size,
    )
    is_moe = bool(model.moe_layers())
    extra_fields = (MOE_FIELDS if is_moe else []) + [f"val_bpb_{n}" for n in source_vals]
    logger = MetricsLogger(run_dir, extra_fields=extra_fields) if log else None
    tokens_per_step = cfg.tokens_per_step
    if log:
        n = model.num_parameters()
        active = f" ({model.num_active_parameters() / 1e6:.2f}M active)" if is_moe else ""
        print(f"model {n / 1e6:.2f}M params{active} | {info.name} x{ctx.world_size} "
              f"| precision={info.precision} | {tokens_per_step:,} tokens/step "
              f"| steps {step}->{t.max_steps}")  # fmt: skip

    def save(final: bool = False, name: str | None = None) -> None:
        """Write last.pt (or, with ``name``, a kept copy such as snap_<step>.pt). Rank 0 only."""
        if not ctx.is_main:
            return
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "step": step, "config": asdict(cfg),
            "final": final,
        }  # fmt: skip
        if name is None:
            save_checkpoint(run_dir, state)
        else:
            save_checkpoint(run_dir, state, name=name)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    summary: dict = {"losses": [], "val": []}
    tps_rows: list[float] = []  # tokens/s of every logging interval (for the run's result.json)
    snapshot_steps = set(t.snapshot_steps)
    model.train()
    start_time, t_log, tok_log = time.perf_counter(), time.perf_counter(), 0
    loss_acc, loss_n = 0.0, 0  # loss_acc stays on the device: no host sync per micro-batch
    moe_acc = None  # MoE expert counts summed over the logging interval (also on the device)
    amp_dtype = info.amp_dtype
    stopped_early = False

    try:
        while step < t.max_steps:
            lr = lr_at(step, cfg.optim, t.max_steps)
            for g, base in zip(optimizer.param_groups, base_lrs, strict=True):
                # Every group follows the same schedule *shape*, scaled to its own peak. (The
                # AdamW groups use ``lr`` itself, so plain-AdamW runs are bit-identical to before.)
                g["lr"] = lr if base == cfg.optim.lr else base * (lr / cfg.optim.lr)

            if is_sft:
                # Each micro-batch's loss is a mean over ITS trained targets, and those counts
                # differ from batch to batch (a story-heavy batch has many more than a tool-call
                # one). Weighting every micro-batch equally would give a target in a sparse batch
                # more pull than one in a dense batch; weighting it by its share of the step's
                # targets, over ALL ranks, makes the gradient exactly the mean over targets.
                micro = [next(loader) for _ in range(local_accum)]
                counts = [(b[1] != IGNORE_INDEX).sum() for b in micro]
                all_targets = torch.stack(counts).sum().float()
                if ctx.active:
                    all_reduce_inplace(all_targets)
                shares = [c / all_targets.clamp(min=1) for c in counts]
            for k in range(local_accum):
                amp_ctx = (torch.autocast(device.type, dtype=amp_dtype)
                           if amp_dtype else contextlib.nullcontext())  # fmt: skip
                if is_sft:
                    x, y, seg = micro[k]
                    with amp_ctx:
                        _, loss = fwd(x, y, segment_ids=seg)
                    (scaler.scale_loss(loss) * shares[k]).backward()
                    loss_acc = loss_acc + loss.detach() * shares[k]
                else:
                    x, y = next(loader)
                    with amp_ctx:
                        _, loss = fwd(x, y)
                    # divide by the GLOBAL micro-batch count so that summing over ranks = the mean
                    (scaler.scale_loss(loss) / t.grad_accum_steps).backward()
                    loss_acc = loss_acc + loss.detach() / t.grad_accum_steps
            loss_n += 1

            if ctx.active:
                all_reduce_grads(model.parameters())
            grad_norm, ok = scaler.unscale_and_clip(model.parameters(), cfg.optim.grad_clip)
            if ok:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if is_moe:  # load balancing: a bias step per layer, no gradient involved (D-017)
                counts = model.balance_moe(all_reduce_inplace if ctx.active else None)
                moe_acc = counts if moe_acc is None else moe_acc + counts
            step += 1
            tok_log += tokens_per_step

            if step % t.log_interval == 0 or step == t.max_steps:
                sync()
                now = time.perf_counter()
                total = all_reduce_sum(loss_acc, device) if ctx.active else float(loss_acc)
                avg = total / max(loss_n, 1)
                row = dict(
                    step=step, tokens_seen=step * tokens_per_step, loss=avg, lr=lr,
                    grad_norm=grad_norm, tokens_per_sec=tok_log / (now - t_log),
                    loss_scale=scaler.scale, skipped=scaler.skipped_steps,
                    elapsed_s=now - start_time,
                )  # fmt: skip
                moe_note = ""
                if is_moe:
                    row["moe_max_load"], row["moe_drop"] = summarize_stats(moe_acc)
                    summary["moe"] = (row["moe_max_load"], row["moe_drop"])
                    moe_note = (f" | max load {row['moe_max_load']:.2f}x "
                                f"| dropped {100 * row['moe_drop']:.2f}%")  # fmt: skip
                    moe_acc = None
                summary["losses"].append((step, avg))
                summary["tokens_per_sec"] = row["tokens_per_sec"]
                tps_rows.append(row["tokens_per_sec"])
                if log:
                    logger.log(**row)
                    print(f"step {step:6d} | loss {avg:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} "
                          f"| {row['tokens_per_sec']:,.0f} tok/s{moe_note}")  # fmt: skip
                loss_acc, loss_n, t_log, tok_log = 0.0, 0, now, 0

            if step % t.eval_interval == 0 or step == t.max_steps:
                by_source = {  # bits per byte on each source's own validation set (a mix only)
                    name: evaluate(model, vs, cfg, device, amp_dtype) / math.log(2) / bpt
                    for name, (vs, bpt) in source_vals.items()
                }
                if by_source:
                    # NOT one pass over the union set: evaluate() reads it front to back, so the
                    # first source would fill all eval_steps batches and the others never be seen.
                    bpb = sum(val_bytes[n] * b for n, b in by_source.items()) / val_bytes_total
                    vl = bpb * math.log(2) * val_bytes_per_token  # bits/byte → nats/token
                else:
                    vl = evaluate(model, val_shards, cfg, device, amp_dtype)
                    bpb = vl / math.log(2) / bytes_per_token  # nats/token → bits/byte
                summary["val"].append((step, vl, bpb))
                for name, v in by_source.items():
                    summary.setdefault("val_sources", {}).setdefault(name, []).append((step, v))
                if log:
                    logger.log(step=step, tokens_seen=step * tokens_per_step, val_loss=vl,
                               val_bpb=bpb, elapsed_s=time.perf_counter() - start_time,
                               **{f"val_bpb_{n}": v for n, v in by_source.items()})  # fmt: skip
                    per_source = "".join(f" | {n} {v:.4f}" for n, v in by_source.items())
                    print(f"  >> val loss {vl:.4f} | val bpb {bpb:.4f}{per_source}")

            if step % t.ckpt_interval == 0:
                save()
            if step in snapshot_steps:
                save(name=f"snap_{step}.pt")
            if t.max_minutes:
                over = (time.perf_counter() - start_time) / 60 >= t.max_minutes
                if ctx.active:
                    over = any_rank(over, device)  # all ranks must stop on the same step
                if over:
                    stopped_early = True
                    break
    finally:
        loader.close()

    save(final=not stopped_early)
    if logger:
        logger.close()
    summary.update(
        step=step, finished=not stopped_early, skipped_steps=scaler.skipped_steps,
        world_size=ctx.world_size, active_params=model.num_active_parameters(),
    )  # fmt: skip
    if ctx.is_main:
        _write_result(
            run_dir, cfg, summary, model.num_parameters(), bytes_per_token,
            time.perf_counter() - start_time, tps_rows,
        )  # fmt: skip
    if log:
        print("time budget reached: checkpoint saved, re-run to resume." if stopped_early
              else "training complete.")  # fmt: skip
    return summary


def _write_result(
    run_dir: Path,
    cfg: Config,
    summary: dict,
    n_params: int,
    bytes_per_token: float,
    elapsed_s: float,
    tps_rows: list[float],
) -> None:
    """``result.json``: the few numbers a sweep needs, so nobody has to parse metrics.csv.

    The hyper-parameters are not repeated here; they are in ``config.yaml`` next to it. A run
    that stopped on its time budget is written with ``finished: false`` and is not "done".
    """
    val = summary["val"]
    final = val[-1] if val else None
    tail = [loss for _, loss in summary["losses"][-5:]]
    # The first intervals include compile / warm-up; the median ignores that and thermal drift.
    steady = tps_rows[2:] or tps_rows
    result = {
        "run_name": cfg.train.run_name,
        "finished": summary["finished"],
        "step": summary["step"],
        "tokens": summary["step"] * cfg.tokens_per_step,
        "params": n_params,
        "active_params": summary["active_params"],  # = params unless a mixture of experts
        "bytes_per_token": bytes_per_token,
        "final_val_loss": final[1] if final else None,
        "final_val_bpb": final[2] if final else None,
        "best_val_bpb": min(v[2] for v in val) if val else None,
        "diverged": bool(final) and not math.isfinite(final[1]),
        "final_train_loss": sum(tail) / len(tail) if tail else None,
        "tokens_per_sec": statistics.median(steady) if steady else None,
        "elapsed_s": elapsed_s,
        "skipped_steps": summary["skipped_steps"],
        "val_curve": [list(v) for v in val],
    }
    if "moe" in summary:  # busiest expert's load / ideal and dropped share, last logging interval
        result["moe_max_load"], result["moe_drop"] = summary["moe"]
    if "val_sources" in summary:  # bits per byte on each source's own validation set (mixed data)
        result["val_bpb_sources"] = {
            n: [list(v) for v in c] for n, c in summary["val_sources"].items()
        }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
