"use client";

import { useEffect, useState } from "react";
import {
  AssistantRuntimeProvider,
  useLocalRuntime,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import { Thread } from "@/components/thread.aui";
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar";
import { ThreadListSidebar } from "@/components/threadlist-sidebar.aui";
import { tinyGptAdapter } from "@/lib/tinygpt-adapter";
import { localThreadListAdapter } from "@/lib/local-threads";

type Status = {
  mode: "mock" | "model" | "offline";
  params_m?: number;
  step?: number;
};

// Which model is behind /api/chat: the real one, the mock, or a server that is not running.
const ModelBadge = () => {
  const [status, setStatus] = useState<Status | null>(null);
  useEffect(() => {
    const load = () =>
      fetch("/api/status")
        .then((r) => r.json() as Promise<Status>)
        .then(setStatus)
        .catch(() => setStatus({ mode: "offline" }));
    load();
    window.addEventListener("focus", load);
    return () => window.removeEventListener("focus", load);
  }, []);
  const label =
    status === null
      ? "…"
      : status.mode === "model"
        ? `${status.params_m}M · SFT model, step ${status.step}`
        : status.mode === "mock"
          ? "mock (no model connected)"
          : "server offline: run scripts/serve.py";
  return <span className="text-muted-foreground text-sm">{label}</span>;
};

export const Assistant = () => {
  const runtime = useRemoteThreadListRuntime({
    runtimeHook: () => useLocalRuntime(tinyGptAdapter),
    adapter: localThreadListAdapter,
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <SidebarProvider>
        <div className="flex h-dvh w-full pr-0.5">
          <ThreadListSidebar />
          <SidebarInset>
            <header className="flex h-14 shrink-0 items-center gap-2 px-3">
              <SidebarTrigger />
              <span className="text-lg font-medium">tiny-gpt</span>
              <ModelBadge />
            </header>
            <div className="flex-1 overflow-hidden">
              <Thread />
            </div>
          </SidebarInset>
        </div>
      </SidebarProvider>
    </AssistantRuntimeProvider>
  );
};
