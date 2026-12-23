"""Run the runs of a sweep: one training subprocess each, pinned to a GPU (Phase 6).

Why subprocesses and not a loop in one process: a run that crashes (out of memory, a diverged
fp16 run) cannot take the sweep down, every run starts from a clean CUDA state, and pinning a
process to one GPU with CUDA_VISIBLE_DEVICES makes two GPUs run two *different* runs at once, which
for a 4-19M-parameter model is far more efficient than data-parallel training of one run.

Resumable: a run whose ``result.json`` says ``finished`` is skipped. Run the same command again
after a session dies and only the rest happens. A finished run whose saved ``config.yaml`` no longer
matches the spec is *stale*: the runner stops and says so instead of mixing old and new results.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tinygpt.config import config_to_dict, load_config
from tinygpt.sweep.spec import RunSpec

CKPT_NAME = "last.pt"
PREV_CKPT_NAME = "last_prev.pt"  # the trainer keeps the checkpoint before the newest one


@dataclass
class Outcome:
    name: str
    status: str  # done | skipped | failed | not_started
    seconds: float = 0.0
    detail: str = ""


def read_result(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "result.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def full_overrides(run: RunSpec, out_dir: Path) -> list[str]:
    """The run's overrides plus where it writes (last, so they win)."""
    return [*run.overrides, f"train.out_dir={out_dir.as_posix()}", f"train.run_name={run.name}"]


def stale_reason(run: RunSpec, base: Path, out_dir: Path) -> str | None:
    """None if the finished run on disk was made with this run's config; else what differs."""
    saved_path = out_dir / run.name / "config.yaml"
    if not saved_path.exists():
        return "no config.yaml next to the result"
    saved = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
    wanted = config_to_dict(load_config(base, full_overrides(run, out_dir)))
    diffs = []
    for section in wanted:
        for key, value in wanted[section].items():
            if saved.get(section, {}).get(key) != value:
                diffs.append(f"{section}.{key}: {saved.get(section, {}).get(key)!r} -> {value!r}")
    return "; ".join(diffs) or None


def _command(run: RunSpec, base: Path, out_dir: Path, repo_root: Path) -> list[str]:
    return [
        sys.executable,
        str(repo_root / "scripts" / "train.py"),
        str(base),
        *full_overrides(run, out_dir),
    ]


def prune_checkpoints(run_dir: Path) -> int:
    """Delete the resume checkpoints of a finished run; returns the bytes freed.

    A sweep needs a run's numbers (result.json, metrics.csv), not its weights, and on Kaggle every
    file in the working folder has to be downloaded afterwards: a 4M-parameter run leaves 44 MB of
    weights plus optimizer state, and the trainer keeps the previous checkpoint too (last_prev.pt,
    in case the newest one is corrupt). ``snap_*.pt`` stays: WSD branches start from those."""
    freed = 0
    for name in (CKPT_NAME, PREV_CKPT_NAME, CKPT_NAME + ".tmp", PREV_CKPT_NAME + ".tmp"):
        path = run_dir / name
        if path.exists():
            freed += path.stat().st_size
            path.unlink()
    return freed


def _run_one(run, base, out_dir, repo_root, gpu, timeout_s, prune=False) -> Outcome:
    run_dir = out_dir / run.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if run.resume_from and not (run_dir / CKPT_NAME).exists():
        # WSD branch: start from another sweep's snapshot (path relative to the sweeps root).
        shutil.copy(out_dir.parent / run.resume_from, run_dir / CKPT_NAME)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "src"), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    t0 = time.perf_counter()
    with open(run_dir / "stdout.log", "a", encoding="utf-8") as log_file:
        try:
            proc = subprocess.run(
                _command(run, base, out_dir, repo_root),
                cwd=repo_root, env=env, stdout=log_file, stderr=subprocess.STDOUT,
                timeout=timeout_s or None,
            )  # fmt: skip
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -1
            log_file.write("\n[sweep] killed: run timeout\n")
    seconds = time.perf_counter() - t0
    result = read_result(run_dir)
    if code == 0 and result and result.get("finished"):
        if prune:
            prune_checkpoints(run_dir)
        return Outcome(run.name, "done", seconds, f"val bpb {result['final_val_bpb']:.4f}")
    tail = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()[-4:]
    return Outcome(run.name, "failed", seconds, f"exit {code}: " + " | ".join(tail))


def execute(
    runs: list[RunSpec],
    *,
    repo_root: Path,
    base: Path,
    out_dir: Path,
    devices: list[str | None],
    max_minutes: float = 0.0,
    run_timeout_minutes: float = 0.0,
    force: bool = False,
    prune: bool = False,
    log: Callable[[str], None] = print,
) -> list[Outcome]:
    """Run everything that is not finished yet. ``devices`` has one entry per parallel worker:
    a GPU index to pin it to, or None for an unpinned worker (CPU runs). ``prune`` deletes each
    finished run's last.pt (see ``prune_checkpoints``)."""
    outcomes: dict[str, Outcome] = {}
    pending: queue.Queue[RunSpec] = queue.Queue()
    stale = []
    for run in runs:
        run_dir = out_dir / run.name
        result = read_result(run_dir)
        if result and result.get("finished") and not force:
            why = stale_reason(run, base, out_dir)
            if why:
                stale.append(f"  {run.name}: {why}")
            else:
                outcomes[run.name] = Outcome(run.name, "skipped", 0.0, "already finished")
                continue
        missing_snapshot = (
            run.resume_from
            and not (run_dir / CKPT_NAME).exists()
            and not (out_dir.parent / run.resume_from).exists()
        )
        if missing_snapshot:
            raise FileNotFoundError(
                f"{run.name}: resume_from {run.resume_from!r} does not exist under "
                f"{out_dir.parent} (run the sweep that makes the snapshot first)"
            )
        pending.put(run)
    if stale:
        raise RuntimeError(
            "finished runs on disk were made with a different config (rename them, move them "
            "away, or pass --force to overwrite):\n" + "\n".join(stale)
        )

    lock = threading.Lock()
    deadline = time.perf_counter() + max_minutes * 60 if max_minutes else None
    total = pending.qsize()
    started = [0]

    def worker(device: str | None, idx: int) -> None:
        tag = f"gpu {device}" if device is not None else f"worker {idx}"
        while True:
            try:
                run = pending.get_nowait()
            except queue.Empty:
                return
            if deadline is not None and time.perf_counter() > deadline:
                with lock:
                    outcomes[run.name] = Outcome(run.name, "not_started", 0.0, "time budget used")
                continue
            with lock:
                started[0] += 1
                log(f"[{tag}] start {run.name}  ({started[0]}/{total})")
            out = _run_one(run, base, out_dir, repo_root, device, run_timeout_minutes * 60, prune)
            with lock:
                outcomes[run.name] = out
                log(f"[{tag}] {out.status} {run.name} in {out.seconds / 60:.1f} min  {out.detail}")

    threads = [
        threading.Thread(target=worker, args=(dev, i), daemon=True) for i, dev in enumerate(devices)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return [outcomes[r.name] for r in runs]
