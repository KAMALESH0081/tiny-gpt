import { isAllowedRequestContext } from "../request-context";
import { upstreamUrl } from "../upstream";

// Which model answers: the Python server (TINYGPT_API_URL set and reachable), the mock, or a
// server that is configured but not running. The header badge reads this.
export async function GET(req: Request) {
  if (!isAllowedRequestContext(req)) {
    return Response.json(
      { error: "Cross-origin requests are not allowed." },
      { status: 403 },
    );
  }
  const upstream = upstreamUrl();
  if (!upstream) return Response.json({ mode: "mock" });
  try {
    const res = await fetch(new URL("/health", upstream), {
      signal: AbortSignal.timeout(2000),
    });
    if (!res.ok) return Response.json({ mode: "offline" });
    return Response.json({ ...(await res.json()), mode: "model" });
  } catch {
    return Response.json({ mode: "offline" });
  }
}
