"""Generation: sampling, KV cache, int8 weight-only quantization, chat CLI (Phases 3, 11)."""

from tinygpt.inference.generate import generate
from tinygpt.inference.quant import QuantEmbedding, QuantLinear, quantize_model, weight_bytes
from tinygpt.inference.sampling import filter_logits, sample_logits
from tinygpt.inference.static_decode import GraphDecoder

__all__ = [
    "GraphDecoder",
    "QuantEmbedding",
    "QuantLinear",
    "filter_logits",
    "generate",
    "quantize_model",
    "sample_logits",
    "weight_bytes",
]
