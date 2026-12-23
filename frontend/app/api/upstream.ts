// Where the model server listens: scripts/serve.py of this repository, on its default port. Set
// TINYGPT_API_URL to another address, or to an empty value (TINYGPT_API_URL=) to use the built-in
// mock instead. (A route file may only export route handlers, so this lives in its own module.)
export const upstreamUrl = () =>
  process.env.TINYGPT_API_URL ?? "http://127.0.0.1:8000/chat";
