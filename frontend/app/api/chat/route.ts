import type { ChatTurn, StreamEvent } from "@/lib/tinygpt-adapter";
import { isAllowedRequestContext } from "../request-context";
import { upstreamUrl } from "../upstream";

// This forwards the conversation to the real model (scripts/serve.py in the repository root).
// With TINYGPT_API_URL set to an empty value a mock answers instead: it speaks the same NDJSON
// protocol and uses the same four tools, so the UI can be developed without the model.
export async function POST(req: Request) {
  if (!isAllowedRequestContext(req)) {
    return Response.json(
      { error: "Cross-origin requests are not allowed." },
      { status: 403 },
    );
  }
  const body = (await req.json().catch(() => undefined)) as
    | { messages?: ChatTurn[] }
    | undefined;
  if (!Array.isArray(body?.messages)) {
    return Response.json(
      { error: "`messages` must be an array." },
      { status: 400 },
    );
  }

  const upstream = upstreamUrl();
  if (upstream) {
    try {
      const res = await fetch(upstream, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: req.signal,
      });
      return new Response(res.body, {
        status: res.status,
        headers: { "content-type": "application/x-ndjson" },
      });
    } catch {
      // Say what is wrong in the chat itself instead of a bare "Backend error: 500".
      const message = `Cannot reach the tiny-gpt server at ${upstream}. Start it with \`python scripts/serve.py\` in the repository root, or set TINYGPT_API_URL= (empty) in .env.local to use the mock.`;
      return new Response(JSON.stringify({ type: "error", message }) + "\n", {
        headers: { "content-type": "application/x-ndjson" },
      });
    }
  }

  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      const send = (ev: StreamEvent) =>
        controller.enqueue(encoder.encode(JSON.stringify(ev) + "\n"));
      try {
        for await (const ev of mockAgent(body.messages!, req.signal)) send(ev);
      } catch (e) {
        if (!req.signal.aborted) send({ type: "error", message: String(e) });
      }
      controller.close();
    },
  });
  return new Response(stream, {
    headers: { "content-type": "application/x-ndjson" },
  });
}

// ---- mock model --------------------------------------------------------------------------
// Mimics the planned agent loop: generate -> <|tool_call|>{json} -> run tool -> <|tool_result|> -> continue.

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function* streamText(
  text: string,
  signal: AbortSignal,
): AsyncGenerator<StreamEvent> {
  for (const word of text.split(/(?<= )/)) {
    if (signal.aborted) return;
    await sleep(30);
    yield { type: "text", delta: word };
  }
}

const UNITS: Record<string, [string, number]> = {
  km: ["length", 1000],
  m: ["length", 1],
  cm: ["length", 0.01],
  mi: ["length", 1609.344],
  miles: ["length", 1609.344],
  ft: ["length", 0.3048],
  kg: ["mass", 1],
  g: ["mass", 0.001],
  lb: ["mass", 0.45359237],
  lbs: ["mass", 0.45359237],
};

const TOOLS: Record<string, (args: Record<string, unknown>) => unknown> = {
  calculator: ({ expression }) => {
    const expr = String(expression);
    if (!/^[\d+\-*/().\s]+$/.test(expr))
      return { error: "unsupported expression" };
    return { value: Number(Function(`"use strict"; return (${expr})`)()) };
  },
  convert: ({ value, from_unit, to_unit }) => {
    const a = UNITS[String(from_unit)],
      b = UNITS[String(to_unit)];
    if (!a || !b || a[0] !== b[0])
      return { error: `cannot convert ${from_unit} to ${to_unit}` };
    return {
      value: +((Number(value) * a[1]) / b[1]).toFixed(4),
      unit: to_unit,
    };
  },
  date: () => ({
    date: new Date().toISOString().slice(0, 10),
    weekday: new Date().toLocaleDateString("en-US", { weekday: "long" }),
  }),
  search: ({ query }) => ({
    results: [
      {
        title: `Stub result for "${query}"`,
        snippet: "The search tool is a stub in this demo.",
      },
    ],
  }),
};

function pickTool(
  text: string,
): { name: string; args: Record<string, unknown> } | null {
  const conv = text.match(
    /([\d.]+)\s*(km|m|cm|mi|miles|ft|kg|g|lbs?)\s+(?:to|in)\s+(km|m|cm|mi|miles|ft|kg|g|lbs?)\b/i,
  );
  if (conv)
    return {
      name: "convert",
      args: {
        value: Number(conv[1]),
        from_unit: conv[2].toLowerCase(),
        to_unit: conv[3].toLowerCase(),
      },
    };
  const math = text.match(/[\d(][\d+\-*/().\s]*[+\-*/][\d+\-*/().\s]*[\d)]/);
  if (math) return { name: "calculator", args: { expression: math[0].trim() } };
  if (/\b(date|today|day is it)\b/i.test(text))
    return { name: "date", args: { op: "today" } };
  if (/\b(search|look up|who is|what is)\b/i.test(text))
    return { name: "search", args: { query: text.replace(/[?.!]+$/, "") } };
  return null;
}

async function* mockAgent(
  turns: ChatTurn[],
  signal: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const lastUser = [...turns].reverse().find((t) => t.role === "user");
  const text =
    lastUser?.content.map((p) => (p.type === "text" ? p.text : "")).join("") ??
    "";

  const call = pickTool(text);
  if (!call) {
    yield* streamText(
      "I'm a mock of **tiny-gpt**: set `TINYGPT_API_URL` to talk to the real model. Try asking me to calculate `12 * (3 + 4)`, convert `5 km to miles`, tell you today's date, or search for something.",
      signal,
    );
    return;
  }

  yield* streamText("Let me use a tool for that.", signal);
  const id = `call_${crypto.randomUUID().slice(0, 8)}`;
  await sleep(300);
  yield { type: "tool_call", id, name: call.name, args: call.args };
  await sleep(500);
  const result = TOOLS[call.name](call.args);
  yield { type: "tool_result", id, result };
  yield* streamText(`\n\nResult: \`${JSON.stringify(result)}\``, signal);
}
