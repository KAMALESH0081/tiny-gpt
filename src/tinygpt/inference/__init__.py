"""Generation: sampling, KV cache, int8 weight-only quantization, chat CLI (Phases 3, 11)."""

from tinygpt.inference.generate import generate
from tinygpt.inference.sampling import filter_logits, sample_logits

__all__ = ["filter_logits", "generate", "sample_logits"]
