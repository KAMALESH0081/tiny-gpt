import type {
  ChatModelAdapter,
  TextMessagePart,
  ThreadMessage,
  ToolCallMessagePart,
} from "@assistant-ui/react";

// Wire format shared with the backend (mock route now, the Python tiny-gpt server later).
// Request:  { messages: ChatTurn[] }
// Response: NDJSON, one StreamEvent per line.
export type ChatPart =
  | { type: "text"; text: string }
  | {
      type: "tool_call";
      id: string;
      name: string;
      args: unknown;
      result?: unknown;
    };

export type ChatTurn = { role: "user" | "assistant"; content: ChatPart[] };

export type StreamEvent =
  | { type: "text"; delta: string }
  | { type: "tool_call"; id: string; name: string; args: unknown }
  | { type: "tool_result"; id: string; result: unknown }
  | { type: "error"; message: string };

const toTurns = (messages: readonly ThreadMessage[]): ChatTurn[] =>
  messages
    .filter((m) => m.role !== "system")
    .map((m) => ({
      role: m.role as "user" | "assistant",
      content: m.content.flatMap((part): ChatPart[] => {
        if (part.type === "text") return [{ type: "text", text: part.text }];
        if (part.type === "tool-call")
          return [
            {
              type: "tool_call",
              id: part.toolCallId,
              name: part.toolName,
              args: part.args,
              result: part.result,
            },
          ];
        return [];
      }),
    }));

type Part = TextMessagePart | ToolCallMessagePart;

export const tinyGptAdapter: ChatModelAdapter = {
  async *run({ messages, abortSignal }) {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ messages: toTurns(messages) }),
      signal: abortSignal,
    });
    if (!res.ok || !res.body) throw new Error(`Backend error: ${res.status}`);

    // Parts stay in arrival order, so text before and after a tool call renders around it.
    const parts: Part[] = [];
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line) as StreamEvent;
        const last = parts.at(-1);
        if (ev.type === "text") {
          if (last?.type === "text")
            parts[parts.length - 1] = { ...last, text: last.text + ev.delta };
          else parts.push({ type: "text", text: ev.delta });
        } else if (ev.type === "tool_call") {
          const args = (ev.args ?? {}) as ToolCallMessagePart["args"];
          parts.push({
            type: "tool-call",
            toolCallId: ev.id,
            toolName: ev.name,
            args,
            argsText: JSON.stringify(args),
          });
        } else if (ev.type === "tool_result") {
          const i = parts.findIndex(
            (p) => p.type === "tool-call" && p.toolCallId === ev.id,
          );
          if (i >= 0)
            parts[i] = {
              ...(parts[i] as ToolCallMessagePart),
              result: ev.result,
            };
        } else if (ev.type === "error") {
          throw new Error(ev.message);
        }
      }
      // Each yield replaces the message so far.
      yield { content: parts.map((p) => ({ ...p })) };
    }
  },
};
