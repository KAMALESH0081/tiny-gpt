"""The CUDA-graph decoder against the eager one (GPU only: runs on Kaggle, skipped elsewhere)."""

from __future__ import annotations

import pytest
import torch

from tinygpt.config import load_config
from tinygpt.inference import GraphDecoder, generate, quantize_model
from tinygpt.model import GPT

pytestmark = pytest.mark.gpu


def _model(quant: bool):
    torch.manual_seed(0)
    model = GPT(load_config("configs/debug_cpu.yaml").model)
    return (quantize_model(model) if quant else model).cuda().eval()


@pytest.mark.parametrize("quant", [False, True])
def test_the_recorded_graph_writes_the_tokens_the_normal_decode_writes(quant):
    model = _model(quant)
    prompt = torch.randint(0, model.cfg.vocab_size, (3, 9), device="cuda")
    want = generate(model, prompt, 16, temperature=0.0)[:, 9:]
    dec = GraphDecoder(model, 3)  # a graph on CUDA
    assert dec.use_graph
    got = dec.greedy(prompt, 16)
    assert (got == want).float().mean() > 0.97  # equal up to a rounding-flipped near tie
    other = torch.randint(0, model.cfg.vocab_size, (3, 5), device="cuda")
    again = dec.greedy(other, 16)  # a new sequence replays the same recording
    assert (again == generate(model, other, 16, temperature=0.0)[:, 5:]).float().mean() > 0.97
