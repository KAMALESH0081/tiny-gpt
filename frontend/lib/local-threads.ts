import {
  useAui,
  type ExportedMessageRepositoryItem,
  type RemoteThreadListAdapter,
  type ThreadHistoryAdapter,
} from "@assistant-ui/react";
import { createAssistantStream } from "assistant-stream";
import { useMemo } from "react";

// Chat history kept in the browser's localStorage, like ChatGPT's sidebar but without a server.
type ThreadRow = {
  id: string;
  title?: string;
  status: "regular" | "archived";
  updatedAt: number;
};
type StoredThread = {
  headId: string | null;
  items: ExportedMessageRepositoryItem[];
};

const THREADS_KEY = "tinygpt:threads";
const msgsKey = (id: string) => `tinygpt:messages:${id}`;

const read = <T>(key: string, fallback: T): T => {
  const raw = localStorage.getItem(key);
  return raw ? (JSON.parse(raw) as T) : fallback;
};
const write = (key: string, value: unknown) =>
  localStorage.setItem(key, JSON.stringify(value));

const readThreads = () => read<ThreadRow[]>(THREADS_KEY, []);
const patchThread = (id: string, patch: Partial<ThreadRow>) =>
  write(
    THREADS_KEY,
    readThreads().map((t) =>
      t.id === id ? { ...t, ...patch, updatedAt: Date.now() } : t,
    ),
  );
const toMetadata = (t: ThreadRow) => ({
  remoteId: t.id,
  title: t.title,
  status: t.status,
});

function useLocalHistory() {
  const aui = useAui();
  const history = useMemo<ThreadHistoryAdapter>(() => {
    const save = async (item: ExportedMessageRepositoryItem) => {
      const { remoteId } = await aui.threadListItem.initialize();
      const stored = read<StoredThread>(msgsKey(remoteId), {
        headId: null,
        items: [],
      });
      const i = stored.items.findIndex((x) => x.message.id === item.message.id);
      if (i >= 0) stored.items[i] = item;
      else stored.items.push(item);
      write(msgsKey(remoteId), {
        headId: item.message.id,
        items: stored.items,
      });
      patchThread(remoteId, {});
    };
    return {
      async load() {
        const { remoteId } = aui.threadListItem.getState();
        if (!remoteId) return { messages: [] };
        const stored = read<StoredThread>(msgsKey(remoteId), {
          headId: null,
          items: [],
        });
        return {
          headId: stored.headId,
          // JSON turned createdAt into a string; the runtime wants a Date.
          messages: stored.items.map((x) => ({
            ...x,
            message: { ...x.message, createdAt: new Date(x.message.createdAt) },
          })),
        };
      },
      append: save,
      update: save,
    };
  }, [aui]);
  return useMemo(() => ({ history }), [history]);
}

export const localThreadListAdapter: RemoteThreadListAdapter = {
  async list() {
    const threads = readThreads().sort((a, b) => b.updatedAt - a.updatedAt);
    return { threads: threads.map(toMetadata) };
  },
  async initialize() {
    const id = crypto.randomUUID();
    write(THREADS_KEY, [
      ...readThreads(),
      { id, status: "regular", updatedAt: Date.now() },
    ]);
    return { remoteId: id, externalId: undefined };
  },
  async fetch(remoteId) {
    const t = readThreads().find((x) => x.id === remoteId);
    if (!t) throw new Error(`Thread ${remoteId} not found`);
    return toMetadata(t);
  },
  async rename(remoteId, title) {
    patchThread(remoteId, { title });
  },
  async archive(remoteId) {
    patchThread(remoteId, { status: "archived" });
  },
  async unarchive(remoteId) {
    patchThread(remoteId, { status: "regular" });
  },
  async delete(remoteId) {
    write(
      THREADS_KEY,
      readThreads().filter((t) => t.id !== remoteId),
    );
    localStorage.removeItem(msgsKey(remoteId));
  },
  // Titles the chat with the start of its first message. Swap in a model call for smarter titles.
  async generateTitle(remoteId, messages) {
    const first = messages[0]?.content.find((p) => p.type === "text");
    const text = first?.type === "text" ? first.text : "New chat";
    const title = Array.from(text).slice(0, 40).join("");
    patchThread(remoteId, { title });
    return createAssistantStream((controller) => {
      controller.appendText(title);
    });
  },
  unstable_useAdapters: useLocalHistory,
};
