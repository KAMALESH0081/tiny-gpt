"""Decoding with a CUDA graph (Phase 11).

Measured on a T4 (docs/EXPERIMENTS.md, Phase 11): one decode step of this 19M model takes about
10 ms whether the batch is 1 or 32, and the KV cache saves nothing at batch 1. The GPU is not busy;
the CPU is: a step is about a hundred tiny kernels, and the Python code that launches them one by
one is the bottleneck. A CUDA graph records the whole step once and replays it with a single launch.

For the recording every shape must be fixed (see ``StaticKVCache``): the new token goes into a
static input tensor, its position into a static ``decode_pos`` tensor, the step writes its key/value
at that position and attends over the whole cache with a mask. Each step then costs a copy of the
token, a fill of the position and one replay.

On a CPU (or with ``use_graph=False``) the same fixed-shape step runs eagerly: slower, but it is the
reference the graph must match, and the tests run it.
"""

from __future__ import annotations

import torch

from tinygpt.model import GPT


class GraphDecoder:
    """Fixed-batch greedy/sampled decoding. ``prefill`` once, then ``step`` per token."""

    def __init__(self, model: GPT, batch_size: int, use_graph: bool | None = None):
        self.model = model.eval()
        self.device = model.final_norm.weight.device
        self.cache = model.new_cache(batch_size, static=True)
        self.tok = torch.zeros(batch_size, 1, dtype=torch.long, device=self.device)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.device)
        self.use_graph = self.device.type == "cuda" if use_graph is None else use_graph
        self.length = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.logits: torch.Tensor | None = None

    def _run(self) -> torch.Tensor:
        logits, _ = self.model(self.tok, cache=self.cache, last_only=True)
        return logits[:, -1]

    @torch.no_grad()
    def prefill(self, prompt: torch.Tensor) -> torch.Tensor:
        """Feed the (B, T) prompt (the normal, dynamic-shape path); returns its last logits."""
        self.cache.reset()
        self.cache.decode_pos = None
        # (the recorded graph stays valid for a new sequence: same tensors, the cache just refills)
        logits, _ = self.model(prompt, cache=self.cache, last_only=True)
        self.length = prompt.size(1)
        self.cache.decode_pos = self.pos
        return logits[:, -1]

    @torch.no_grad()
    def _capture(self) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):  # warm up outside the graph (allocator, kernel choice)
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self._run()

    @torch.no_grad()
    def step(self, token: torch.Tensor) -> torch.Tensor:
        """Feed one new token per row ((B,) ids) at the next position; returns the next logits.
        The returned tensor is overwritten by the next call: use it before stepping again."""
        if self.length >= self.model.cfg.seq_len:
            raise ValueError("the sequence reached the model's seq_len")
        self.tok.copy_(token[:, None])
        self.pos.fill_(self.length)
        self.length += 1
        if not self.use_graph:
            return self._run()
        if self.graph is None:
            self._capture()  # (the warm-up runs write position ``length`` with this very token)
        self.graph.replay()
        return self.logits

    @torch.no_grad()
    def greedy(self, prompt: torch.Tensor, new: int) -> torch.Tensor:
        """The (B, new) greedy continuation of ``prompt``."""
        out = []
        logits = self.prefill(prompt)
        for _ in range(new):
            nxt = logits.argmax(-1)
            out.append(nxt)
            logits = self.step(nxt)
        return torch.stack(out, dim=1)
