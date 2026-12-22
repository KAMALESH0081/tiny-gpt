"""Gradio demo: type the start of a story and watch the model continue it, token by token.

Usage:
    pip install gradio            # or: pip install -e ".[demo]"
    python scripts/app.py D:/tinygpt_data/runs/base-tinystories/last.pt
Then open http://127.0.0.1:7860. It only listens on your own machine.

This is a base (pretrained-only) model trained on TinyStories, so it continues simple children's
stories; it does not follow instructions or answer questions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import torch

from tinygpt.config import ModelConfig
from tinygpt.inference.sampling import sample_logits
from tinygpt.model import GPT
from tinygpt.tokenizer.bpe import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint

EXAMPLES = [
    "Once upon a time, there was a little girl named Lily.",
    "One day, a small dog found a big red ball in the park.",
    "Tom and his mom went to the store. Tom wanted",
    "The sun was shining and the birds were singing. Ben said,",
]


def load(ckpt_path: str, tok_path: str) -> tuple[GPT, BPETokenizer, int]:
    ck = load_checkpoint(Path(ckpt_path))
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, BPETokenizer.load(tok_path), int(ck["step"])


def build_app(model: GPT, tok: BPETokenizer, step: int) -> gr.Blocks:
    @torch.no_grad()
    def stream(prompt, max_new, temperature, top_p, top_k, seed):
        ids = tok.encode(prompt or "Once upon a time")
        room = model.cfg.seq_len - len(ids)
        if room <= 0:
            yield "Prompt is too long for the model's context window."
            return
        max_new = min(int(max_new), room)
        g = torch.Generator().manual_seed(int(seed))
        cache = model.new_cache(1)
        inp = torch.tensor([ids])
        new: list[int] = []
        for _ in range(max_new):
            logits, _ = model(inp, cache=cache, last_only=True)
            nxt = sample_logits(
                logits[:, -1],
                temperature=max(float(temperature), 1e-4),
                top_k=int(top_k) or None,
                top_p=float(top_p) if top_p < 1.0 else None,
                generator=g,
            )
            t = int(nxt.item())
            if t == tok.eos_id:
                break
            new.append(t)
            inp = nxt[:, None]
            yield prompt + tok.decode(new)
        yield prompt + tok.decode(new)

    with gr.Blocks(title="tiny-gpt") as demo:
        gr.Markdown(
            f"# tiny-gpt\n18.9M-parameter GPT written from scratch, pretrained on TinyStories "
            f"(checkpoint step {step}). It **continues** a story; it does not follow instructions."
        )
        prompt = gr.Textbox(label="Start of the story", value=EXAMPLES[0], lines=3)
        with gr.Row():
            max_new = gr.Slider(10, 400, value=200, step=10, label="Max new tokens")
            temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature")
            top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="Top-p (1 = off)")
            top_k = gr.Slider(0, 200, value=0, step=1, label="Top-k (0 = off)")
            seed = gr.Number(value=0, label="Seed", precision=0)
        out = gr.Textbox(label="Story", lines=14)
        gr.Button("Generate", variant="primary").click(
            stream, [prompt, max_new, temperature, top_p, top_k, seed], out
        )
        gr.Examples(EXAMPLES, inputs=prompt)
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/tokenizer/tok16k.json")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    model, tok, step = load(args.checkpoint, args.tokenizer)
    build_app(model, tok, step).queue().launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
