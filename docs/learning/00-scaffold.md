# Phase 0: Scaffold: what to learn

## What was built
- `src/tinygpt/config.py`: typed configs, YAML `extends:`, CLI overrides, strict validation
- `src/tinygpt/utils/device.py`: picks device + precision from the GPU's compute capability
- `src/tinygpt/utils/repro.py`: seeds every RNG
- Tooling: `pyproject.toml`, ruff, pytest, GitHub Actions CI

## Key ideas

**1. Configs are part of the experiment.** An ablation is only valid if you *know* which settings
ran. Three bugs this design prevents:
- a typo (`n_layers: 12`) silently ignored → the run used the default. Here it is an error;
- YAML 1.1 parses `3e-4` as a **string**. Here it is coerced to a float for float fields;
- "which config produced this checkpoint?" Here the resolved config is saved with every run.

**2. Precision depends on hardware.**
| GPU | Compute cap. | fp16 tensor cores | bf16 | torch.compile |
|---|---|---|---|---|
| GTX 1060 | 6.1 | no | no | no (Triton needs ≥ 7.0) |
| T4 | 7.5 | yes | no (emulated, slow) | yes |
| A100 / RTX 30xx+ | 8.0+ | yes | yes | yes |

fp16 has 5 exponent bits, so its smallest normal value is ≈ 6e-5. Small gradients underflow to
zero, so the loss is multiplied by a scale (e.g. 2¹⁶) before `backward()` and the gradients are
divided by it again before the optimizer step. bf16 has fp32's exponent range, so it needs no scaling.

**3. Parameter budget of the default model** (`python scripts/show_config.py configs/base.yaml`):
- embedding 16384 × 384 ≈ 6.3M (tied with the LM head, so it is counted once)
- per layer ≈ 1.57M (attention 0.39M with GQA + SwiGLU 1.18M) × 8 layers ≈ 12.6M
- total ≈ **18.9M**. A third of the model is the embedding, which is typical for small models and
  is why vocab size is an ablation in Phase 6.

## Try it
```powershell
python scripts/show_config.py configs/base.yaml model.n_layer=12 model.d_model=512 model.n_head=8
python scripts/show_config.py configs/base.yaml model.n_layers=12   # see the strict-key error
pytest -v
```
