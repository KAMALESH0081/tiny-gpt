"""Throughput accounting: FLOPs per token and Model FLOPs Utilisation (MFU).

MFU = (FLOPs the model *needs* per second) / (the chip's peak FLOPs per second). It is the honest
way to say how well a training loop uses the hardware, independent of how many tokens/s that
happens to be. Follows PaLM (Chowdhery et al., 2022, appendix B):

    FLOPs/token (fwd + bwd) = 6 * N_matmul  +  12 * n_layer * d_model * seq_len

  * 6 N: each weight takes 2 FLOPs forward (multiply+add) and 4 backward (input and weight grads).
  * 12 L d T: the attention score and value products, which have no weights. PaLM does NOT halve
    this for the causal mask, so we don't either (it keeps numbers comparable with the literature).
  * N_matmul counts parameters that sit in a matrix multiply. The tied embedding is used as the LM
    head, so it counts once; an *untied* input embedding is only a lookup and is excluded.
Recomputed work (activation checkpointing) and the optimizer step are not "model FLOPs".
"""

from __future__ import annotations

from tinygpt.config import ModelConfig

# Peak dense tensor-core FLOPs/s at fp16 with fp32 accumulate, from vendor datasheets.
# The GTX 1060 has no tensor cores and runs fp16 at 1/64 of its fp32 rate, so its fp16 "peak" is
# lower than its fp32 peak (4.4 TFLOPS): fp16 gives it no speedup, only memory savings.
PEAK_TFLOPS = {
    "tesla t4": 65.0,
    "nvidia geforce gtx 1060": 4.4,  # fp32 peak (the fast path on this chip)
}


def flops_per_token(cfg: ModelConfig) -> float:
    n = cfg.num_active_params_estimate()  # a mixture of experts only computes the experts it uses
    if not cfg.tie_embeddings:
        n -= cfg.vocab_size * cfg.d_model  # untied input embedding is a lookup, not a matmul
    return 6.0 * n + 12.0 * cfg.n_layer * cfg.d_model * cfg.seq_len


def peak_tflops(device_name: str) -> float | None:
    name = device_name.lower()
    for key, val in PEAK_TFLOPS.items():
        if key in name:
            return val
    return None


def mfu(
    tokens_per_sec: float, cfg: ModelConfig, device_name: str, n_devices: int = 1
) -> float | None:
    peak = peak_tflops(device_name)
    if peak is None:
        return None
    return tokens_per_sec * flops_per_token(cfg) / (peak * 1e12 * n_devices)
