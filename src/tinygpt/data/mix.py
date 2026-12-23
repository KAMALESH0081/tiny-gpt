"""Merge shard folders of several sources into one mixed dataset (Phase 8).

Each source was tokenized by ``scripts/prepare_data.py`` with the SAME tokenizer into its own
folder. The mix is just the union of their training shards: the loader draws windows in
proportion to shard length (data/loader.py), so a source's share of the training stream is its
share of the tokens. Choose the shares by choosing how many tokens each source contributes
(``max_train_tokens`` keeps only whole shards, so build the sources with smaller shards for finer
control).

Validation: every source keeps its own set, ``val_<name>``, listed in ``val_sets`` with that
source's own bytes-per-token (what bits-per-byte needs, taken from its ``meta.json``); ``val`` is
the union of all of them. The trainer evaluates each source separately and logs ``val_bpb_<name>``
(stories and web text compress very differently, so one mixed number would hide that). Its
headline ``val_bpb`` is those numbers weighted by the bytes of each full validation set. It never
evaluates ``val`` itself: the loader reads a split front to back, so a capped pass over the union
would only ever see the first source.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def _place(src: Path, dst: Path, link: bool) -> None:
    """Hard-link the shard (instant, no extra disk) when allowed, else copy it."""
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:  # another volume, or a file system without hard links
            pass
    shutil.copy2(src, dst)


def _place_shards(
    src_dir: Path, out_dir: Path, split: str, name: str, shards: list[dict], link: bool
) -> list[dict]:
    """Bring a source's shards into the mix under their own names; returns the new meta entries."""
    entries = []
    for i, s in enumerate(shards):
        fname = f"{split}_{name}_{i:04d}.bin"
        _place(src_dir / s["file"], out_dir / fname, link)
        entries.append({"file": fname, "tokens": s["tokens"]})
    return entries


def mix_datasets(
    sources: dict[str, str | Path],
    out_dir: str | Path,
    max_train_tokens: dict[str, int] | None = None,
    link: bool = True,
) -> dict:
    """Build ``out_dir`` from ``{name: shard folder}``; returns (and saves) its meta dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    caps = max_train_tokens or {}
    metas = {}
    for name, src in sources.items():
        if not name.isidentifier():  # it ends up in file names, meta keys and CSV columns
            raise ValueError(f"source name '{name}' must be letters, digits and underscores")
        metas[name] = json.loads((Path(src) / "meta.json").read_text(encoding="utf-8"))
    first = next(iter(metas.values()))
    for name, m in metas.items():
        for key in ("vocab_size", "eos_id", "tokenizer_fingerprint", "dtype"):
            if m[key] != first[key]:
                raise ValueError(
                    f"source '{name}' differs from the others in '{key}': "
                    "the sources of one mix must all come from the same tokenizer"
                )

    meta: dict = {k: first[k] for k in ("dtype", "vocab_size", "eos_id", "tokenizer_fingerprint")}
    meta["train"], meta["val"] = {"tokens": 0, "shards": []}, {"tokens": 0, "shards": []}
    meta["val_sets"], meta["sources"] = [], {}
    n_docs = n_bytes = n_tokens = 0
    for name, src in sources.items():
        m, d = metas[name], Path(src)
        kept, taken = [], 0
        for s in m["train"]["shards"]:  # whole shards, in order, until the cap
            if name in caps and taken + s["tokens"] > caps[name]:
                break
            kept.append(s)
            taken += s["tokens"]
        if not kept:
            raise ValueError(f"source '{name}': max_train_tokens={caps.get(name)} keeps no shard")
        meta["train"]["shards"] += _place_shards(d, out, "train", name, kept, link)
        val = _place_shards(d, out, "val", name, m["val"]["shards"], link)
        meta["val"]["shards"] += val
        meta[f"val_{name}"] = {
            "tokens": m["val"]["tokens"],
            "shards": val,
            "bytes_per_token": m["bytes_per_token"],
        }
        meta["train"]["tokens"] += taken
        meta["val"]["tokens"] += m["val"]["tokens"]
        meta["val_sets"].append(name)
        meta["sources"][name] = {
            "train_tokens": taken,
            "train_tokens_available": m["train"]["tokens"],
            "val_tokens": m["val"]["tokens"],
            "num_docs": m["num_docs"],
            "num_bytes": m["num_bytes"],
            "bytes_per_token": m["bytes_per_token"],
        }
        n_docs += m["num_docs"]
        n_bytes += m["num_bytes"]
        n_tokens += m["train"]["tokens"] + m["val"]["tokens"]
    meta["num_docs"], meta["num_bytes"] = n_docs, n_bytes
    meta["bytes_per_token"] = n_bytes / max(n_tokens, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
