---
license: mit
language:
- en
pipeline_tag: text-generation
library_name: pytorch
tags:
- from-scratch
- small-language-model
- tool-calling
- agent
- sft
- grpo
- rotary-embedding
- grouped-query-attention
- muon
- educational
datasets:
- roneneldan/TinyStories
- HuggingFaceFW/fineweb-edu
- roneneldan/TinyStoriesInstruct
- HuggingFaceTB/smoltalk
---

# tiny-gpt: an 18.9M-parameter chat and tool-calling model built from scratch

A small GPT-style language model where every stage was written by hand in plain PyTorch: BPE tokenizer, model,
AdamW and Muon optimizers, training loop, SFT, DPO/GRPO, KV cache, int8 quantization and the agent loop. No
`transformers` model code and no pretrained weights. Trained on free Kaggle T4 GPUs.

**This is a learning project, not a useful assistant.** It calls four tools, chats a little and writes simple
stories. It gets facts wrong.

Code, design decisions and every experiment: https://github.com/KAMALESH0081/tiny-gpt

![A real chat with the model, replayed as a terminal recording](demo.gif)

## Model

| | |
|---|---|
| Parameters | 18.88M (embedding and output head tied) |
| Shape | 8 layers, width 384, 6 query heads / 2 key-value heads, context 1,024 tokens |
| Architecture | pre-RMSNorm, rotary embeddings, SwiGLU, grouped-query attention, QK-norm, no biases |
| Tokenizer | own byte-level BPE, 16,384 tokens |
| Weights | fp32, 72 MB (int8 at load time: 18 MB, same measured quality) |

## How to use

The model uses its own code, so it does not load with `transformers`.

```bash
git clone https://github.com/KAMALESH0081/tiny-gpt && cd tiny-gpt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
# put model.pt and tokenizer.json from this page into release/
python scripts/chat.py --checkpoint release/model.pt --tokenizer release/tokenizer.json
```

A CPU is enough. Add `--int8` for int8 weights.

| File | What it is |
|---|---|
| `model.pt` | `{"model": state_dict, "config": {"model": ...}}`, loads with `torch.load(..., weights_only=True)` |
| `config.json` | the model shape |
| `tokenizer.json` | BPE merges and the chat special tokens |

**Tools:** `calculator`, unit `convert`, `date` and a small built-in fact `search`. The model writes a call as
`<|tool_call|>{"name": ..., "arguments": {...}}<|end|>`; `agent/loop.py` runs it and feeds the result back.

## How it was trained

1. **Pretraining:** 1.0B tokens, 32.7% TinyStories and 67.3% FineWeb-Edu, Muon + AdamW with a warmup-stable-decay
   schedule, 2.3 hours on two T4s. Validation bits per byte: 0.533 on stories, 1.162 on web text.
2. **SFT:** 37,112 conversations (synthetic tool dialogues, story requests from TinyStoriesInstruct, everyday chat
   from SmolTalk), loss on the assistant's turns only. [The conversations are public](https://www.kaggle.com/datasets/kamal2026/tinygpt-sft-conversations).
3. **GRPO:** 200 steps of group-relative policy optimization on tool-call rewards. This is the published model.

## Evaluation

Share of tool turns whose call gives the right result, one seed, per turn on fixed conversation histories.

| Set | SFT only | SFT + GRPO (this model) |
|---|---|---|
| Wordings seen in training | 99.2% | 98.8% |
| New wordings | 67.6% | 68.5% |
| After a story, seen wordings | 86.6% | 95.3% |
| After a story, new wordings | 50.6% | 64.9% |

## Limitations

- **New phrasings often fail:** about 1 in 3 tool turns is wrong on wordings unlike the training data.
- **It calls tools when it should just talk.** GRPO made this worse: on new wordings, correct plain-text replies
  fell from 77.8% to 60.9%.
- **Factual answers are unreliable**, and stories lose the thread.
- English only. The data and training have no safety filtering or alignment beyond the above: do not use it for
  anything that matters.

## Future work
Planned, not built yet:

- **Fast inference in C++ and Rust:** run the model without Python, reusing the exported weights and tokenizer, with a KV cache and
  fused int8 kernels (int8 saves memory today but gives no speed in PyTorch), measured against the PyTorch numbers.
- **An API with LangChain support:** serve the model over HTTP so that it plugs into LangChain apps and agents, tool calls included.

## License

Weights and code: MIT. Training data keep their own licenses: TinyStories and TinyStoriesInstruct
(CDLA-Sharing-1.0), FineWeb-Edu (ODC-BY 1.0), SmolTalk everyday conversations (Apache-2.0).
