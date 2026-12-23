# tiny-gpt React chat

A ChatGPT-style chat UI for [tiny-gpt](https://github.com/KAMALESH0081/tiny-gpt). It was scaffolded from the
[assistant-ui](https://github.com/assistant-ui/assistant-ui) default template with its `chatgpt` preset
(`npx assistant-ui create -t default -p chatgpt`) and then adapted.

- Sidebar chat history (new, rename, archive, delete), saved in the browser's `localStorage`
- Streaming replies with Markdown, copy, edit, regenerate, and branch switching
- Tool calls shown inline as collapsible cards with their arguments and results
- At most 4 exchanges per chat (the planned SFT dialogue length); after that it offers a new chat

This folder is the `frontend/` of the tiny-gpt repository. `/api/chat` talks to the **real SFT model** served by `scripts/serve.py`
(`http://127.0.0.1:8000` by default; set `TINYGPT_API_URL` to change it, see `.env.example`), or to a built-in **mock** when
`TINYGPT_API_URL` is set to an empty value. Both use the same four tools: `calculator`, `convert`, `date`, `search` (a stub over
165 facts). The header shows which one answers.

```bash
# 1. the model server, from the repository root (stays running; localhost only)
python scripts/serve.py            # http://127.0.0.1:8000

# 2. this UI, in a second terminal
cd frontend
npm install                        # once
npm run dev                        # http://localhost:3000
```

Try: `What is 17 times 23?`, `Convert 5 miles to kilometers.`, `What is the capital of France?`, then a follow-up like
`Now subtract 100.`, or just `Hello, who are you?`. The model is 19M parameters: expect wrong answers when a question is
worded in a way its training data never used.

## The protocol the Python server speaks

**Request** `POST` JSON: the whole conversation, with previous tool calls and their results:

```json
{ "messages": [
  { "role": "user", "content": [{ "type": "text", "text": "what is 2+2?" }] },
  { "role": "assistant", "content": [
      { "type": "tool_call", "id": "call_1", "name": "calculator", "args": { "expression": "2+2" }, "result": { "value": 4 } },
      { "type": "text", "text": "2 + 2 = 4." } ] },
  { "role": "user", "content": [{ "type": "text", "text": "and times 3?" }] }
] }
```

**Response**: NDJSON, one event per line, in the order the model produces them:

```json
{"type":"text","delta":"Let me "}
{"type":"tool_call","id":"call_2","name":"calculator","args":{"expression":"4*3"}}
{"type":"tool_result","id":"call_2","result":{"value":12}}
{"type":"text","delta":"That makes 12."}
{"type":"error","message":"..."}
```

The server owns the agent loop (generate → parse `<|tool_call|>{json}` → run the tool → append
`<|tool_result|>` → continue, ≤ 4 rounds); the UI only renders the events. Tool results are plain strings
(`"391"`, `"The capital of France is Paris."`, `"error: division by zero"`). The server turns the conversation
into the template the model was trained on (`src/tinygpt/posttrain/chat.py`, decision D-020):

```
<|system|>You are a helpful assistant. You can call these tools: ...<|end|>
<|user|>what is 2+2?<|end|>
<|assistant|><|tool_call|>{"name": "calculator", "arguments": {"expression": "2+2"}}<|end|>
<|tool_result|>4<|end|>
<|assistant|>2 + 2 = 4.<|end|>
<|user|>and times 3?<|end|>
<|assistant|>
```

`GET /api/status` (this app) asks the server's `GET /health` which checkpoint is loaded.

## Where things are

| File | What it does |
|---|---|
| `app/assistant.tsx` | Runtime wiring: `useRemoteThreadListRuntime` + `useLocalRuntime` |
| `lib/tinygpt-adapter.ts` | Sends the conversation to `/api/chat`; turns NDJSON events into text and tool-call parts |
| `lib/local-threads.ts` | Chat list and messages in `localStorage` |
| `app/api/chat/route.ts` | Proxy to the model server (`app/api/upstream.ts`), or the mock when `TINYGPT_API_URL` is empty |
| `app/api/status/route.ts` | Which model is behind the chat: server, mock, or server offline |
| `components/thread.aui.tsx` | Chat view, composer, 4-exchange limit |
