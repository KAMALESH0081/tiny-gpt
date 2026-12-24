"""Serve the model to the web UI (Phase 9; the UI is the ``frontend/`` folder).

Usage:
    python scripts/serve.py            # the GRPO checkpoint in D:/tinygpt_data/runs/grpo, port 8000
    python scripts/serve.py --checkpoint X.pt --port 8000 --temperature 0.7 [--int8]

Then, in tiny_gpt_react: set TINYGPT_API_URL=http://127.0.0.1:8000/chat in .env.local and run
``npm run dev``. The Next.js route forwards each request here, so the browser never talks to this
server (it listens on localhost only, and has no login: do not expose it).

  POST /chat    the UI's conversation as JSON -> a stream of one JSON event per line (NDJSON):
                {"type":"text","delta":...} / {"type":"tool_call",...} / {"type":"tool_result",...}
                / {"type":"error","message":...}
  GET  /health  which model is loaded

Standard library only. One request at a time (the model is one object), the others wait.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from tinygpt.agent.loop import Agent
from tinygpt.agent.wire import messages_from_turns
from tinygpt.config import ModelConfig
from tinygpt.inference import quantize_model
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint

MAX_BODY = 1 << 20  # a conversation is a few KB; refuse anything near a megabyte


def make_handler(agent: Agent, info: dict):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok", **info})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/chat":
                return self._json(404, {"error": "not found"})
            try:
                size = int(self.headers.get("content-length", "0"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("missing or oversized body")
                messages = messages_from_turns(json.loads(self.rfile.read(size))["messages"])
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                return self._json(400, {"error": f"bad request: {e}"})
            self.send_response(200)
            self.send_header("content-type", "application/x-ndjson")
            self.send_header("cache-control", "no-cache")
            self.end_headers()  # HTTP/1.0: the body ends when the connection closes
            try:
                with lock:
                    try:
                        for event in agent.run(messages):
                            self.wfile.write(json.dumps(event).encode() + b"\n")
                    except Exception as e:  # tell the UI instead of cutting the stream silently
                        self.wfile.write(
                            json.dumps({"type": "error", "message": str(e)}).encode() + b"\n"
                        )
            except (BrokenPipeError, ConnectionResetError):
                pass  # the user pressed stop or closed the tab: generation ends with the loop

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", default="D:/tinygpt_data/runs/grpo/last.pt")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/sft16k/tokenizer.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--temperature", type=float, default=0.7, help="answers only; calls are greedy")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--int8", action="store_true", help="int8 weights: a quarter of the memory")
    args = p.parse_args()

    ck = load_checkpoint(Path(args.checkpoint))
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    params_m = round(model.num_parameters() / 1e6, 1)
    if args.int8:
        quantize_model(model)  # Phase 11
    model.to(torch.device(args.device)).eval()
    agent = Agent(
        model,
        ChatFormat(BPETokenizer.load(args.tokenizer)),
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )
    info = {
        "checkpoint": Path(args.checkpoint).name,
        "step": ck["step"],
        "params_m": params_m,
        "int8": args.int8,
        "device": args.device,
    }
    del ck  # the optimizer state and the rest of the checkpoint are not needed to serve
    server = ThreadingHTTPServer((args.host, args.port), make_handler(agent, info))
    where = f"http://{args.host}:{args.port}"
    print(f"serving {info} on {where}  (POST /chat, GET /health)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
