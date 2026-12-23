"""Sweep tooling (Phase 6, CPU): spec expansion, resumable runner, report tables."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest
import yaml

from tinygpt.config import ConfigError, load_config, save_config
from tinygpt.sweep import (
    execute,
    expand_spec,
    load_runs,
    load_spec,
    lr_optimum,
    optimum_table,
    pivot,
    read_result,
    select,
    table,
    variant_table,
)
from tinygpt.sweep.report import cell, flatten, varying_keys
from tinygpt.sweep.runner import full_overrides, stale_reason

ROOT = Path(__file__).resolve().parents[1]
BASE = (ROOT / "configs" / "debug_cpu.yaml").as_posix()  # absolute, so it ignores the repo root


def spec_of(**kw) -> dict:
    return {"name": "t", "base": BASE, **kw}


# ---- expansion -------------------------------------------------------------------------------


def test_grid_expands_into_named_runs_with_the_budget_resolved():
    spec = spec_of(
        common=[
            "train.micro_batch_size=2",
            "train.grad_accum_steps=2",
        ],  # 2 x 2 x 64 = 256 tok/step
        tokens=2560,
        warmup_tokens=512,
        evals=5,
        grid={
            "optim.lr": [0.001, 0.002],
            "width": {  # a bundle axis: several overrides that belong together
                "d64": ["model.d_model=64"],
                "d32": ["model.d_model=32", "model.n_head=2", "model.n_kv_head=1"],
            },
        },
    )
    runs = expand_spec(spec, ROOT)
    assert [r.name for r in runs] == ["lr0.001-d64", "lr0.001-d32", "lr0.002-d64", "lr0.002-d32"]
    first = runs[0]
    assert {"train.max_steps=10", "optim.warmup_steps=2", "train.eval_interval=2"} <= set(
        first.overrides
    )
    assert first.info["tokens"] == 2560 and first.info["tokens_per_step"] == 256
    assert "model.n_kv_head=1" in runs[1].overrides and "optim.lr=0.002" in runs[3].overrides


def test_batch_size_sweep_is_fixed_token_not_fixed_step():
    spec = spec_of(
        tokens=8192,
        grid={
            "batch": {
                "small": ["train.micro_batch_size=2", "train.grad_accum_steps=1"],  # 128 tok/step
                "large": ["train.micro_batch_size=2", "train.grad_accum_steps=4"],  # 512 tok/step
            }
        },
    )
    small, large = expand_spec(spec, ROOT)
    assert "train.max_steps=64" in small.overrides and "train.max_steps=16" in large.overrides
    assert small.info["tokens"] == large.info["tokens"] == 8192


def test_text_bytes_budget_gives_each_tokenizer_the_same_amount_of_text(tmp_path):
    for name, bpt in (("v8k", 3.0), ("v32k", 5.0)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(json.dumps({"bytes_per_token": bpt}))
    spec = spec_of(
        text_bytes=30_000,
        common=[f"data.data_dir={tmp_path.as_posix()}", "train.micro_batch_size=1"],
        grid={"data.dataset": ["v8k", "v32k"]},
    )
    a, b = expand_spec(spec, ROOT)
    # more bytes per token -> fewer tokens for the same text: 30000/3 = 10000, 30000/5 = 6000
    assert a.info["tokens"] > b.info["tokens"]
    assert abs(a.info["tokens"] - 10_000) < 64 and abs(b.info["tokens"] - 6_000) < 64
    assert a.info["bytes_per_token"] == 3.0


def test_seeds_repeat_every_run_and_cli_overrides_win():
    spec = spec_of(grid={"optim.lr": [0.001]}, seeds=[1, 2], tokens=1024)
    runs = expand_spec(spec, ROOT, extra_overrides=["data.data_dir=/somewhere"])
    assert [r.name for r in runs] == ["lr0.001-s1", "lr0.001-s2"]
    assert "train.seed=2" in runs[1].overrides
    ov = runs[0].overrides
    assert ov.index("data.data_dir=/somewhere") < ov.index(next(o for o in ov if "max_steps" in o))


def test_spec_validation(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"name": "x", "base": BASE, "bogus": 1}))
    with pytest.raises(ConfigError, match="unknown sweep key"):
        load_spec(bad)
    bad.write_text(yaml.safe_dump({"name": "x", "base": BASE, "tokens": 1, "text_bytes": 1}))
    with pytest.raises(ConfigError, match="either"):
        load_spec(bad)
    bad.write_text(yaml.safe_dump({"base": BASE}))
    with pytest.raises(ConfigError, match="'name:'"):
        load_spec(bad)
    with pytest.raises(ConfigError, match="'grid' and/or a 'runs'"):
        expand_spec(spec_of(), ROOT)
    same = spec_of(runs=[{"name": "a", "set": []}, {"name": "a", "set": []}])
    with pytest.raises(ConfigError, match="duplicate"):
        expand_spec(same, ROOT)
    with pytest.raises(ConfigError, match=r"optim\.lr"):  # an invalid value fails at planning time
        expand_spec(spec_of(grid={"optim.lr": [-1.0]}), ROOT)


# ---- runner: resumable, honest about stale results -------------------------------------------


def _pretend_finished(run, out_dir: Path, base: str, **result):
    run_dir = out_dir / run.name
    run_dir.mkdir(parents=True)
    save_config(load_config(base, full_overrides(run, out_dir)), run_dir / "config.yaml")
    (run_dir / "result.json").write_text(json.dumps({"finished": True, **result}))


def test_finished_runs_are_skipped_and_stale_ones_are_refused(tmp_path):
    out = tmp_path / "t"
    runs = expand_spec(spec_of(grid={"optim.lr": [0.001]}), ROOT)
    _pretend_finished(runs[0], out, BASE, final_val_bpb=0.5)
    kw = dict(repo_root=ROOT, base=Path(BASE), out_dir=out, devices=[None], log=lambda s: None)
    assert [o.status for o in execute(runs, **kw)] == ["skipped"]  # nothing is launched

    changed = expand_spec(
        spec_of(common=["optim.weight_decay=0.3"], grid={"optim.lr": [0.001]}), ROOT
    )
    assert "weight_decay" in stale_reason(changed[0], Path(BASE), out)
    with pytest.raises(RuntimeError, match="different config"):
        execute(changed, **kw)


def test_time_budget_leaves_runs_not_started_and_missing_snapshot_is_an_error(tmp_path):
    out = tmp_path / "t"
    runs = expand_spec(spec_of(grid={"optim.lr": [0.001, 0.002]}), ROOT)
    kw = dict(repo_root=ROOT, base=Path(BASE), out_dir=out, devices=[None], log=lambda s: None)
    outcomes = execute(runs, max_minutes=1e-9, **kw)  # the budget is spent before the first run
    assert [o.status for o in outcomes] == ["not_started", "not_started"]
    branch = expand_spec(spec_of(runs=[{"name": "b", "resume_from": "nope/x/snap_1.pt"}]), ROOT)
    with pytest.raises(FileNotFoundError, match=r"snap_1\.pt"):
        execute(branch, **kw)


# ---- reports ---------------------------------------------------------------------------------


def _fake_run(name: str, lr: float, width: int, bpb: float, **res):
    cfg = {"optim": {"lr": lr}, "model": {"d_model": width}, "train": {"run_name": name}}
    result = {"finished": True, "final_val_bpb": bpb, "final_val_loss": bpb * 2, "elapsed_s": 60}
    return {"name": name, "cfg": flatten(cfg), "result": {**result, **res}}


def test_pivot_marks_the_best_cell_averages_seeds_and_hides_failures():
    runs = [
        _fake_run("a", 0.001, 128, 0.70),
        _fake_run("b", 0.002, 128, 0.64),
        _fake_run("c", 0.002, 128, 0.66),  # a second seed of the same cell
        _fake_run("d", 0.004, 128, 9.0, diverged=True),
        _fake_run("e", 0.001, 384, 0.60),
        _fake_run("f", 0.002, 384, 0.62, finished=False),  # still running: not a result yet
    ]
    assert varying_keys(runs) == ["optim.lr", "model.d_model"]  # run_name is bookkeeping
    text = pivot(runs, "optim.lr", "model.d_model")
    lines = text.splitlines()
    assert lines[0] == "| optim.lr \\ model.d_model | 128 | 384 |"
    row = {ln.split("|")[1].strip(): ln for ln in lines[2:]}
    assert "**0.6500 ±0.0141 (n=2)**" in row["0.002"]  # mean of 0.64 and 0.66, best of column 128
    assert "n/a" in row["0.004"] and "n/a" in row["0.002"].split("|")[3]  # diverged / unfinished
    assert "**0.6000**" in row["0.001"]  # best of column 384 (the unfinished 0.62 never competes)
    assert cell([math.nan]) == "n/a" and cell([0.5]) == "0.5000"


def test_table_shows_only_what_varies_and_flags_problems():
    runs = [_fake_run("a", 0.001, 128, 0.7), _fake_run("d", 0.004, 128, 9.0, diverged=True,
                                                         skipped_steps=3)]  # fmt: skip
    text = table(runs, sort_by_metric=True)
    header = text.splitlines()[0]
    assert "lr" in header and "d_model" not in header  # width is the same in both: not shown
    assert "diverged 3 skipped" in text
    assert text.index("| a |") < text.index("| d |")  # the diverged run sorts last


def test_lr_optimum_reads_between_grid_points_and_fits_the_width_law():
    # bpb = 0.6 + 0.02 * (log2(lr) - log2(lr_star))^2: an exact bowl in log2(lr), so the parabola
    # through the best grid point and its neighbours must find lr_star although it is off the grid.
    def bowl(lr, star):
        return 0.6 + 0.02 * (math.log2(lr) - math.log2(star)) ** 2

    grid = [0.001 * 2**i for i in range(6)]  # 1e-3 ... 3.2e-2
    stars = {128: 0.0105, 256: 0.0052, 384: 0.0035}  # the optimum falls roughly as 1/width
    runs = [
        _fake_run(f"w{w}-{lr:g}", lr, w, bowl(lr, star)) for w, star in stars.items() for lr in grid
    ]
    found = {row["group"]: row for row in lr_optimum(runs)}
    for w, star in stars.items():
        assert not found[str(w)]["at_edge"]
        assert found[str(w)]["interpolated"] == pytest.approx(star, rel=1e-6)
    text = optimum_table(runs)
    assert "∝ model.d_model^-1.0" in text  # 0.0105 -> 0.0052 -> 0.0035 is -1.0 in log-log

    # an optimum outside the swept range is reported as such, never extrapolated
    edge = [_fake_run(f"e{lr:g}", lr, 128, bowl(lr, 0.0001)) for lr in grid]
    (only,) = lr_optimum(edge)
    assert only["at_edge"] and only["interpolated"] is None and only["best_x"] == 0.001
    assert "extend it" in optimum_table(edge)

    # seeds of one cell are averaged before the best point is chosen
    noisy = [_fake_run("a", 0.002, 128, 0.62), _fake_run("b", 0.002, 128, 0.58),
             _fake_run("c", 0.004, 128, 0.61), _fake_run("d", 0.001, 128, 0.65)]  # fmt: skip
    assert lr_optimum(noisy)[0]["best_x"] == 0.002  # mean 0.60 beats 0.61


def test_variant_table_calls_a_difference_real_only_beyond_two_standard_errors():
    # baseline: 5 seeds around 0.600 with a spread of 0.002
    base = [_fake_run(f"base-s{i}", 0.004, 128, 0.600 + d, params=3.67e6)
            for i, d in enumerate([-0.003, -0.001, 0.0, 0.001, 0.003])]  # fmt: skip
    sigma = statistics.stdev(0.600 + d for d in [-0.003, -0.001, 0.0, 0.001, 0.003])
    runs = [
        *base,
        _fake_run("good-s1", 0.004, 128, 0.580, params=3.67e6),  # 10 sigma below, one seed
        _fake_run("good-s2", 0.004, 128, 0.582, params=3.67e6),
        _fake_run("tiny-s1", 0.004, 128, 0.5985),  # 1.5e-3 below the mean: inside the noise
        _fake_run("bad-s1", 0.004, 128, 0.640),
        _fake_run("crash-s1", 0.004, 128, 9.0, diverged=True),
    ]
    text = variant_table(runs, "base")
    rows = {ln.split("|")[1].strip(): ln for ln in text.splitlines()[2:] if ln.startswith("| ")}
    assert "baseline" in rows["base"] and "n=5" in text.splitlines()[-1]
    assert "better" in rows["good"] and "| 2 |" in rows["good"]  # two seeds are one variant
    assert "within noise" in rows["tiny"]
    assert "worse" in rows["bad"]
    assert "no finished run" in rows["crash"]  # a diverged run never counts
    # the standard error of a 1-seed variant against a 5-seed baseline is sigma * sqrt(1 + 1/5)
    z = (0.640 - 0.600) / (sigma * math.sqrt(1 + 1 / 5))
    assert f"{z:+.1f}" in rows["bad"]
    assert text.index("| good |") < text.index("| base |") < text.index("| bad |")  # best first
    # with fewer than 3 baseline seeds there is no noise estimate unless one is given
    few = [base[0], base[1], _fake_run("x-s1", 0.004, 128, 0.58)]
    assert "give --sigma" in variant_table(few, "base")
    assert "better" in variant_table(few, "base", sigma=0.002)
    with pytest.raises(KeyError, match="nope"):
        variant_table(runs, "nope")


def test_select_filters_runs_by_config_value_comparing_numbers_as_numbers():
    runs = [_fake_run("a", 0.008, 128, 0.7), _fake_run("b", 0.002, 128, 0.7),
            _fake_run("c", 0.008, 384, 0.6)]  # fmt: skip
    assert [r["name"] for r in select(runs, ["optim.lr=8e-3"])] == ["a", "c"]
    assert [r["name"] for r in select(runs, ["optim.lr=0.008", "model.d_model=384"])] == ["c"]
    assert select(runs, ["optim.nope=1"]) == []  # a key the runs do not have matches nothing
    assert len(select(runs, [])) == 3
    with pytest.raises(ValueError, match="KEY=VALUE"):
        select(runs, ["optim.lr"])
    named = [{**runs[0], "cfg": {**runs[0]["cfg"], "optim.muon_scale": "spectral"}}]
    assert select(named, ["optim.muon_scale=Spectral"]) == named  # strings ignore case


# ---- end to end: real training subprocesses --------------------------------------------------


@pytest.mark.slow
def test_a_real_sweep_runs_resumes_and_branches_a_wsd_decay(tmp_path, tiny_shards):
    data = [
        f"data.data_dir={tiny_shards.parent.as_posix()}", f"data.dataset={tiny_shards.name}",
        "model.vocab_size=320", "model.seq_len=32", "model.d_model=48", "model.n_head=4",
        "model.n_kv_head=2", "train.micro_batch_size=2", "train.grad_accum_steps=2",
        "train.log_interval=2", "train.eval_steps=2", "train.ckpt_interval=100",
        "optim.warmup_steps=2", "optim.decay_frac=0.0",
    ]  # fmt: skip
    root = tmp_path / "sweeps"
    kw = dict(repo_root=ROOT, base=Path(BASE), devices=[None, None], log=lambda s: None)

    # 1) a two-point learning-rate sweep, two workers
    lr = spec_of(name="lr", common=data, tokens=128 * 8, evals=2, grid={"optim.lr": [0.003, 0.006]})
    runs = expand_spec(lr, ROOT)
    out = execute(runs, out_dir=root / "lr", **kw)
    assert [o.status for o in out] == ["done", "done"]
    assert read_result(root / "lr" / "lr0.003")["step"] == 8
    assert [o.status for o in execute(runs, out_dir=root / "lr", **kw)] == ["skipped", "skipped"]
    table_text = table(load_runs(root / "lr"))
    assert "lr0.003" in table_text and "lr0.006" in table_text

    # 2) a constant-LR run that leaves a snapshot, then a decay branched off it by a second sweep
    stable = spec_of(name="stable", common=data, runs=[
        {"name": "run", "set": ["train.max_steps=6", "train.snapshot_steps=[6]",
                                "train.ckpt_interval=3"]}])  # fmt: skip
    out = execute(expand_spec(stable, ROOT), out_dir=root / "stable", prune=True, **kw)
    assert out[0].status == "done"
    assert (root / "stable" / "run" / "snap_6.pt").exists()  # branches start from it: kept
    leftovers = sorted(f.name for f in (root / "stable" / "run").glob("*.pt*"))
    assert leftovers == ["snap_6.pt"]  # --prune removed last.pt and last_prev.pt (saved at 3 and 6)
    branch = spec_of(name="branch", common=data, runs=[{
        "name": "sqrt", "resume_from": "stable/run/snap_6.pt",
        "set": ["train.max_steps=10", "optim.decay_frac=0.4", "optim.decay_shape=sqrt"],
    }])  # fmt: skip
    assert execute(expand_spec(branch, ROOT), out_dir=root / "branch", **kw)[0].status == "done"
    res = read_result(root / "branch" / "sqrt")
    assert res["finished"] and res["step"] == 10
    rows = (root / "branch" / "sqrt" / "metrics.csv").read_text().splitlines()
    assert rows[1].split(",")[0] == "8"  # it continued from step 6, not from 0
