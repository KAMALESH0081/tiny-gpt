"""Record a chat with the model as an animated GIF, drawn like a terminal (for the README).

The text is what the model really wrote (greedy would repeat; temperature 0.7, fixed seed); only
the typing speed is made up. Needs pillow.

Usage: python scripts/make_demo_gif.py D:/tinygpt_data/release --out docs/img/demo.gif
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from chat import converse
from tinygpt.agent.loop import Agent
from tinygpt.config import ModelConfig
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint

PROMPTS = [
    "Hi! How are you today?",
    "What is 17 times 23?",
    "Convert 5 miles to kilometers.",
    "What day of the week is 2025-03-14?",
]
BG, TEXT, USER, TOOL = "#161616", "#e8e8e8", "#7ab4ff", "#9a9a9a"
WIDTH, HEIGHT, LINE, COLUMNS = 760, 400, 24, 76


def font() -> ImageFont.FreeTypeFont:
    for name in ("consola.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, 16)
        except OSError:
            continue
    return ImageFont.load_default(16)


def frame(lines: list[tuple[str, str]], face) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)
    for i, (text, color) in enumerate(lines[-((HEIGHT - 32) // LINE) :]):
        draw.text((20, 16 + i * LINE), text, font=face, fill=color)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("release", type=Path, help="folder with model.pt and tokenizer.json")
    p.add_argument("--out", type=Path, default=Path("docs/img/demo.gif"))
    args = p.parse_args()

    ck = load_checkpoint(args.release / "model.pt")
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    model.eval()
    torch.manual_seed(0)
    chat = ChatFormat(BPETokenizer.load(args.release / "tokenizer.json"))
    agent = Agent(model, chat, temperature=0.7)

    face = font()
    lines: list[tuple[str, str]] = []
    frames: list[Image.Image] = []
    times: list[int] = []

    def show(extra: list[tuple[str, str]], ms: int) -> None:
        frames.append(frame(lines + extra, face))
        times.append(ms)

    history = []
    for prompt in PROMPTS:
        for n in range(0, len(prompt) + 3, 3):
            show([(f"you> {prompt[:n]}", USER)], 60)
        lines.append((f"you> {prompt}", USER))
        show([], 400)
        said: list[str] = []
        converse(agent, history, prompt, out=lambda s, **_: said.append(s))  # noqa: B023  (used at once)
        text = "bot> "
        for piece in said:
            if piece.startswith(("[tool]", "[result]")):
                lines.extend((part, TOOL) for part in textwrap.wrap(piece, COLUMNS))
                show([], 600)
            elif piece:
                text += piece
                show([(part, TEXT) for part in textwrap.wrap(text, COLUMNS)], 70)
        lines.extend((part, TEXT) for part in textwrap.wrap(text, COLUMNS))
        lines.append(("", TEXT))
        show([], 900)
    times[-1] = 4000
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=times, loop=0,
                   optimize=True)  # fmt: skip
    print(f"wrote {args.out}: {len(frames)} frames, {args.out.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
