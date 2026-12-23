"""Typed, YAML-driven configuration for every tinygpt run.

Design (see docs/DECISIONS.md, D-002):
  * One source of truth: nested dataclasses. Defaults live here, YAML files only override them.
  * Strict: an unknown key (typo like ``n_layers``) is an error, not a silently ignored value.
  * Composable: a YAML file may ``extends:`` one or more parent files (paths relative to itself).
  * Overridable from the CLI with dotted keys: ``train.max_steps=100 model.n_layer=4``.
  * Serializable: the resolved config is saved next to every checkpoint, so a run can be
    reproduced exactly from its output folder.

This module deliberately does NOT import torch, so configs can be loaded/validated anywhere
(CI, laptop without torch, data-prep scripts).
"""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised for any invalid configuration (unknown key, wrong type, failed validation)."""


# --------------------------------------------------------------------------------------
# Config sections. Only fields that are actually used by implemented code belong here;
# each later phase adds its own fields (MoE, MLA, Muon, ...) when it lands.
# --------------------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Architecture hyper-parameters (Phase 3 baseline: a modern Llama-style dense GPT)."""

    vocab_size: int = 16384  # padded to a multiple of 64 → efficient matmuls on GPU
    seq_len: int = 1024  # maximum context length the model is trained on
    d_model: int = 384  # residual stream width
    n_layer: int = 8
    n_head: int = 6  # query heads → head_dim = d_model / n_head = 64
    n_kv_head: int = 2  # GQA (Ainslie et al., 2023): KV heads shared by groups of query heads
    # None → 8/3·d_model for SwiGLU or 4·d_model for ReLU², rounded to 64. Both give the same
    # parameter count (3 matrices of 8/3·d == 2 matrices of 4·d), so the MLP choice is a fair
    # ablation.
    # For mlp="moe" it is only a label: the width of the hidden layer one token runs through
    # (shared expert + top_k routed experts), so it equals the dense model's it is compared with.
    ffn_dim: int | None = None
    # relu2 = squared ReLU (Primer, So et al., 2021); moe = mixture of experts (Phase 7, below)
    mlp: Literal["swiglu", "relu2", "moe"] = "swiglu"
    # ---- Mixture of experts (DeepSeekMoE, Dai et al. 2024), only read when mlp == "moe" ---------
    moe_n_routed: int = 16  # routed experts per layer: small SwiGLUs, each token uses top_k of them
    moe_top_k: int = 6
    moe_expert_dim: int = 128  # hidden width of one routed expert
    moe_shared_dim: int = 256  # hidden width of the always-on shared expert (0 = none)
    # Slots per expert = capacity_factor * (tokens * top_k / n_routed): fixed shapes for
    # torch.compile. Training only: evaluation and decoding never drop a token (Switch Transformer,
    # Fedus et al., 2021).
    moe_capacity_factor: float = 1.25
    # Step of the router bias that balances the experts' loads (DeepSeek-V3: 0.001); 0 = off.
    moe_bias_rate: float = 0.001
    rope_theta: float = 10_000.0  # RoPE base frequency (Su et al., 2021)
    qk_norm: bool = True  # RMSNorm on q and k: stabilises attention logits, helps in fp16
    tie_embeddings: bool = True  # share token embedding and LM head (Press & Wolf, 2017)
    # Zero-initialise a separate (untied) LM head, so the first logits are all 0 and the first loss
    # is exactly ln(vocab). The zero-readout rule of muP (Yang & Hu, 2021); it needs
    # tie_embeddings=false.
    head_zero_init: bool = False
    norm_eps: float = 1e-6
    init_std: float = 0.02
    attn_impl: Literal["manual", "sdpa"] = "sdpa"  # "manual" is the reference; sdpa = fast path
    z_loss: float = 0.0  # PaLM logit z-loss coefficient (1e-4 typical); keeps logsumexp near 0
    # Final-logit soft-capping (Gemma 2, 2024): logits = cap * tanh(logits / cap), so no logit can
    # exceed +-cap. 0 = off (30 is Gemma 2's value). Attention logits need no cap: QK-Norm bounds
    # them.
    logit_softcap: float = 0.0
    # Compute the loss this many tokens at a time instead of building all (B*T, vocab) logits
    # (0 = off). Saves GBs at micro-batch 16 for one extra matmul; then forward() returns no logits.
    ce_chunk_tokens: int = 0
    # Activation checkpointing (Chen et al., 2016): keep only each block's input and recompute its
    # internals in backward: ~1/3 more compute, activation memory that no longer grows with depth.
    checkpoint_blocks: bool = False

    def __post_init__(self) -> None:
        if self.ffn_dim is None:
            if self.mlp == "moe":
                hidden = self.moe_shared_dim + self.moe_top_k * self.moe_expert_dim
                self.ffn_dim = hidden
            else:
                hidden = 8 * self.d_model / 3 if self.mlp == "swiglu" else 4 * self.d_model
                self.ffn_dim = _round_up(int(hidden), 64)
        if self.mlp == "moe":
            _check(
                1 <= self.moe_top_k <= self.moe_n_routed,
                "model.moe_top_k must be between 1 and model.moe_n_routed",
            )
            _check(self.moe_expert_dim > 0, "model.moe_expert_dim must be > 0")
            _check(self.moe_shared_dim >= 0, "model.moe_shared_dim must be >= 0 (0 = no shared)")
            _check(self.moe_capacity_factor > 0, "model.moe_capacity_factor must be > 0")
            _check(self.moe_bias_rate >= 0, "model.moe_bias_rate must be >= 0 (0 = off)")
        _check(self.d_model % self.n_head == 0, "model.d_model must be divisible by model.n_head")
        _check(self.logit_softcap >= 0, "model.logit_softcap must be >= 0 (0 = off)")
        _check(
            not (self.head_zero_init and self.tie_embeddings),
            "model.head_zero_init needs model.tie_embeddings=false (a tied head is the embedding)",
        )
        _check(
            self.n_head % self.n_kv_head == 0,
            "model.n_head must be divisible by model.n_kv_head (GQA groups)",
        )
        _check(self.head_dim % 2 == 0, "head_dim must be even (RoPE rotates dimension pairs)")
        _check(self.vocab_size > 0 and self.seq_len > 0, "vocab_size and seq_len must be > 0")
        _check(self.ce_chunk_tokens >= 0, "model.ce_chunk_tokens must be >= 0")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2) -> int:
        """KV-cache memory per token: 2 (k and v) * layers * kv heads * head_dim * dtype size."""
        return 2 * self.n_layer * self.n_kv_head * self.head_dim * bytes_per_elem

    def num_params_estimate(self) -> int:
        """Analytic parameter count of the dense baseline (verified against the real model
        in Phase 3 tests). Handy for sizing a config before writing any model code."""
        d, hd = self.d_model, self.head_dim
        attn = d * (self.n_head * hd) * 2 + d * (self.n_kv_head * hd) * 2  # q,o + k,v
        if self.mlp == "moe":  # router + routed experts + shared expert, each expert a SwiGLU
            mlp = d * self.moe_n_routed + 3 * d * (
                self.moe_n_routed * self.moe_expert_dim + self.moe_shared_dim
            )
        else:
            mlp = (3 if self.mlp == "swiglu" else 2) * d * self.ffn_dim  # gate+up+down, or up+down
        norms = 2 * d + (2 * hd if self.qk_norm else 0)
        per_layer = attn + mlp + norms
        embed = self.vocab_size * d
        head = 0 if self.tie_embeddings else self.vocab_size * d
        return embed + self.n_layer * per_layer + d + head  # + final norm

    def num_active_params_estimate(self) -> int:
        """Parameters one token actually uses: the whole model minus the routed experts it skips.
        Equal to ``num_params_estimate()`` for a dense model."""
        total = self.num_params_estimate()
        if self.mlp == "moe":
            idle = self.moe_n_routed - self.moe_top_k
            total -= self.n_layer * idle * 3 * self.d_model * self.moe_expert_dim
        return total


@dataclass
class DataConfig:
    """Where tokenized data lives (Phase 2 builds the .bin shards)."""

    dataset: str = "tinystories"  # name of a folder under data_dir
    data_dir: str = "data"
    tokenizer_path: str = "artifacts/tokenizer/tok16k.json"
    # "tokens": random windows of one long token stream (pre-training). "sft": packed conversations
    # with a loss mask and segment ids (Phase 9, posttrain/sft_data.py).
    kind: Literal["tokens", "sft"] = "tokens"


@dataclass
class OptimConfig:
    """Optimizer + LR schedule (both hand-written, see docs/ROADMAP.md Phases 4 and 6)."""

    # "muon" = Muon for the hidden weight matrices, AdamW for everything else (embeddings, norm
    # gains). With "muon", `lr` is the AdamW learning rate and `muon_lr` the matrices' one.
    name: Literal["adamw", "muon"] = "adamw"
    lr: float = 3e-3
    betas: tuple[float, float] = (0.9, 0.95)  # β2=0.95: faster adaptation, standard for LLMs
    eps: float = 1e-8
    weight_decay: float = 0.1  # applied to matrices only, never to norms/embeddings' gains
    grad_clip: float = 1.0
    schedule: Literal["cosine", "wsd"] = "wsd"
    warmup_steps: int = 200
    decay_frac: float = 0.2  # WSD: fraction of training spent in the final decay
    # Shape of the WSD decay (Hagele et al., 2024 found "sqrt" = 1 - sqrt(progress) slightly best).
    decay_shape: Literal["linear", "sqrt", "cosine"] = "linear"
    min_lr_ratio: float = 0.0
    # Multi-tensor (torch._foreach_*) AdamW update and gradient clipping: a handful of kernel
    # launches instead of ~10 per parameter tensor. Same math as the loop version (tests compare).
    # For Muon it also switches on the fast path: shape-batched Newton-Schulz, multi-tensor
    # momentum.
    foreach: bool = False
    # ---- Muon (Jordan et al., 2024), only read when name == "muon" ----------------------------
    muon_lr: float = 0.02  # peak LR of the hidden matrices (same warmup/decay shape as `lr`)
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5  # Newton-Schulz iterations per update
    # How the orthogonal update is scaled per matrix shape (see tinygpt/optim/muon.py):
    # "spectral" = max(1, rows/cols)^0.5 (Jordan; keeps the best LR the same across widths),
    # "rms" = 0.2*sqrt(max(rows, cols)) (Moonlight, Liu et al. 2025; same update RMS as AdamW).
    muon_scale: Literal["spectral", "rms"] = "spectral"
    muon_ns_dtype: Literal["fp32", "fp16", "bf16"] = "fp32"  # precision of the NS matmuls

    def __post_init__(self) -> None:
        _check(self.lr > 0, "optim.lr must be > 0")
        _check(self.muon_lr > 0, "optim.muon_lr must be > 0")
        _check(0.0 <= self.decay_frac <= 1.0, "optim.decay_frac must be in [0, 1]")
        _check(all(0.0 <= b < 1.0 for b in self.betas), "optim.betas must be in [0, 1)")
        _check(0.0 <= self.muon_momentum < 1.0, "optim.muon_momentum must be in [0, 1)")
        _check(self.muon_ns_steps >= 1, "optim.muon_ns_steps must be >= 1")


@dataclass
class TrainConfig:
    """Training loop, precision and bookkeeping."""

    run_name: str = "base"
    out_dir: str = "runs"
    seed: int = 1337
    device: str = "auto"  # auto | cpu | cuda | cuda:1 | mps
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"  # auto → best the GPU supports
    compile: bool = False  # torch.compile needs a GPU with compute capability ≥ 7.0 (not GTX 1060)
    compile_mode: Literal["default", "max-autotune-no-cudagraphs", "reduce-overhead"] = "default"
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    max_steps: int = 5000
    log_interval: int = 10
    eval_interval: int = 250
    eval_steps: int = 20  # validation micro-batches per evaluation; 0 = the whole validation set
    ckpt_interval: int = 500
    max_minutes: float = 0.0  # stop gracefully (with a checkpoint) after N minutes; 0 = no limit
    # Also keep a copy of the checkpoint (snap_<step>.pt) at these steps. With a WSD schedule one
    # long constant-LR run then branches into several short decays: see scripts/sweep.py.
    snapshot_steps: list[int] = field(default_factory=list)
    # Fine-tuning: start from the weights of this checkpoint (fresh optimizer, step 0). Ignored once
    # the run has a checkpoint of its own to resume from, so a restarted job keeps its progress.
    init_from: str = ""

    def __post_init__(self) -> None:
        _check(self.micro_batch_size > 0, "train.micro_batch_size must be > 0")
        _check(self.grad_accum_steps > 0, "train.grad_accum_steps must be > 0")
        _check(self.max_steps > 0, "train.max_steps must be > 0")
        _check(self.eval_steps >= 0, "train.eval_steps must be >= 0 (0 = whole validation set)")
        _check(
            all(isinstance(s, int) and s > 0 for s in self.snapshot_steps),
            "train.snapshot_steps must be a list of positive integers",
        )


@dataclass
class Config:
    """Root config: one object describes a whole run."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def tokens_per_step(self) -> int:
        t = self.train
        return t.micro_batch_size * t.grad_accum_steps * self.model.seq_len


# --------------------------------------------------------------------------------------
# Loading / saving
# --------------------------------------------------------------------------------------


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Build a Config from (optional) YAML file + (optional) ``key.sub=value`` overrides."""
    raw: dict[str, Any] = _load_yaml_tree(Path(path)) if path is not None else {}
    for item in overrides or []:
        _deep_merge(raw, _parse_override(item))
    return _build(Config, raw, "")


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Plain-dict view (tuples → lists) for YAML/JSON logging."""

    def _plain(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_plain(v) for v in x]
        return x

    return _plain(dataclasses.asdict(cfg))


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------------------


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _load_yaml_tree(path: Path, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML file, recursively resolving ``extends:`` (parents first, child wins)."""
    path = path.resolve()
    if path in _stack:
        chain = " -> ".join(p.name for p in (*_stack, path))
        raise ConfigError(f"Cyclic 'extends' in configs: {chain}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping")

    parents = data.pop("extends", None) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        _deep_merge(merged, _load_yaml_tree(path.parent / parent, (*_stack, path)))
    _deep_merge(merged, data)
    return merged


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, val in src.items():
        if isinstance(val, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], val)
        else:
            dst[key] = val
    return dst


def _parse_override(item: str) -> dict[str, Any]:
    """``"model.n_layer=4"`` → ``{"model": {"n_layer": 4}}`` (value parsed as YAML)."""
    if "=" not in item:
        raise ConfigError(f"Override must look like key.sub=value, got {item!r}")
    key, value = item.split("=", 1)
    parts = key.strip().split(".")
    if not all(parts):
        raise ConfigError(f"Bad override key: {key!r}")
    node: dict[str, Any] = {parts[-1]: yaml.safe_load(value)}
    for part in reversed(parts[:-1]):
        node = {part: node}
    return node


def _build(cls: type, data: Any, where: str) -> Any:
    """Recursively turn a dict into dataclass ``cls``, rejecting unknown keys."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"'{where or 'root'}' must be a mapping, got {type(data).__name__}")
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(
            f"Unknown key(s) {unknown} in '{where or 'root'}'. Valid keys: {sorted(names)}"
        )
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        key = f"{where}.{f.name}" if where else f.name
        typ = hints[f.name]
        if is_dataclass(typ):
            kwargs[f.name] = _build(typ, data[f.name], key)
        else:
            kwargs[f.name] = _coerce(data[f.name], typ, key)
    return cls(**kwargs)


def _coerce(val: Any, typ: Any, key: str) -> Any:
    """Check/convert a YAML scalar to the annotated type.

    Gotcha this handles: PyYAML follows YAML 1.1, where ``3e-4`` (no dot) is a *string*,
    not a float. We convert numeric strings for float/int fields instead of failing later.
    """
    origin = get_origin(typ)

    if origin in (Union, types.UnionType):  # Optional[X] / X | None
        args = get_args(typ)
        if val is None and type(None) in args:
            return None
        errors = []
        for arg in (a for a in args if a is not type(None)):
            try:
                return _coerce(val, arg, key)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError("; ".join(errors))

    if origin is Literal:
        if val not in get_args(typ):
            raise ConfigError(f"{key}={val!r} must be one of {list(get_args(typ))}")
        return val

    if origin is tuple:
        args = get_args(typ)
        if not isinstance(val, (list, tuple)) or len(val) != len(args):
            raise ConfigError(f"{key} must be a list of {len(args)} values, got {val!r}")
        return tuple(
            _coerce(v, a, f"{key}[{i}]") for i, (v, a) in enumerate(zip(val, args, strict=True))
        )

    if typ is bool:
        if isinstance(val, bool):
            return val
        raise ConfigError(f"{key} must be true/false, got {val!r}")

    if typ is int:
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():  # e.g. 1e3 written for steps
            return int(val)
        if isinstance(val, str):
            try:
                return int(float(val)) if float(val).is_integer() else _fail(key, val, "int")
            except ValueError:
                pass
        _fail(key, val, "int")

    if typ is float:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, str):
            try:
                return float(val)
            except ValueError:
                pass
        _fail(key, val, "float")

    if typ is str:
        if isinstance(val, str):
            return val
        _fail(key, val, "str")

    return val  # types we don't specially handle pass through unchanged


def _fail(key: str, val: Any, expected: str) -> Any:
    raise ConfigError(f"{key} must be {expected}, got {val!r} ({type(val).__name__})")
