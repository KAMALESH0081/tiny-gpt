"use client";

import {
  ArrowUpIcon,
  BotIcon,
  CheckIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CopyIcon,
  DownloadIcon,
  LoaderIcon,
  PencilIcon,
  RefreshCwIcon,
  SquareIcon,
  ThumbsDownIcon,
  ThumbsUpIcon,
  UserIcon,
} from "lucide-react";
import {
  ActionBarPrimitive,
  AuiIf,
  BranchPickerPrimitive,
  ComposerPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  ThreadListPrimitive,
  ThreadPrimitive,
  useAuiState,
} from "@assistant-ui/react";
import "@assistant-ui/react-markdown/styles/dot.css";

import { Button } from "@/components/ui/button";
import { TooltipIconButton } from "@/components/tooltip-icon-button";
import { MarkdownText } from "@/components/markdown-text";
import { ToolFallback } from "@/components/tool-fallback.aui";
import {
  ComposerAddAttachment,
  ComposerAttachments,
  UserMessageAttachments,
} from "@/components/attachment.aui";
import { cn } from "@/lib/utils";

// tiny-gpt has a 1,024-token context and is SFT'd on dialogues of up to 4 exchanges.
const MAX_EXCHANGES = 4;

export function Thread() {
  const isEmpty = useAuiState((s) => s.thread.isEmpty);

  return (
    <ThreadPrimitive.Root
      className="bg-background text-foreground flex h-full flex-col text-sm"
      style={{
        ["--background" as string]: "var(--aui-background)",
        ["--foreground" as string]: "var(--aui-foreground)",
        ["--muted-foreground" as string]: "var(--aui-muted-foreground)",
        ["--border" as string]: "var(--aui-border)",
        ["--thread-max-width" as string]: "48rem",
        ["--composer-radius" as string]: "1.5rem",
        ["--composer-padding" as string]: "8px",
        ["--composer-bg" as string]: "var(--aui-composer)",
        ["--accent-color" as string]: "var(--aui-accent)",
        ["--accent-foreground" as string]: "var(--aui-accent-foreground)",
      }}
    >
      <ThreadPrimitive.Viewport
        turnAnchor="top"
        className="relative flex flex-1 flex-col overflow-x-auto overflow-y-scroll scroll-smooth"
      >
        <div
          className={cn(
            "mx-auto flex w-full max-w-[var(--thread-max-width)] flex-1 flex-col px-4 pt-4",
            isEmpty && "justify-center",
          )}
        >
          <AuiIf condition={(s) => s.thread.isEmpty}>
            <ThreadWelcome />
          </AuiIf>

          <div className="mb-14 flex flex-col gap-y-6 empty:hidden">
            <ThreadPrimitive.Messages
              components={{
                UserMessage,
                EditComposer,
                AssistantMessage,
              }}
            />
          </div>

          <ThreadPrimitive.ViewportFooter
            className={cn(
              "bg-background flex w-full flex-col gap-4 overflow-visible pb-4",
              !isEmpty &&
                "sticky bottom-0 mt-auto rounded-t-[var(--composer-radius)]",
            )}
          >
            <ComposerOrLimit />
            <p className="text-muted-foreground -mt-2 text-center text-xs">
              tiny-gpt can make mistakes. Check important info.
            </p>
          </ThreadPrimitive.ViewportFooter>
        </div>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
}
function ThreadWelcome() {
  return (
    <div className="mb-6 flex flex-col px-2">
      <p className="fade-in slide-in-from-bottom-1 animate-in fill-mode-both text-2xl font-medium tracking-tight duration-200">
        What can I help with?
      </p>
    </div>
  );
}

function ComposerOrLimit() {
  const atLimit = useAuiState(
    (s) =>
      !s.thread.isRunning &&
      s.thread.messages.filter((m) => m.role === "user").length >=
        MAX_EXCHANGES,
  );
  if (!atLimit) return <Composer />;
  return (
    <div className="flex flex-col items-center gap-3 rounded-[var(--composer-radius)] border border-(--aui-border) p-4 text-center">
      <p className="text-muted-foreground text-sm">
        This chat reached tiny-gpt's {MAX_EXCHANGES}-exchange limit.
      </p>
      <ThreadListPrimitive.New
        render={<Button size="sm" className="rounded-full px-4" />}
      >
        Start a new chat
      </ThreadListPrimitive.New>
    </div>
  );
}

function Composer() {
  return (
    <ComposerPrimitive.Root className="relative flex w-full flex-col">
      <ComposerPrimitive.AttachmentDropzone
        render={
          <div className="flex w-full cursor-text flex-col gap-2 rounded-[var(--composer-radius)] border border-[color-mix(in_oklab,var(--aui-border)_60%,transparent)] bg-[var(--composer-bg)] p-[var(--composer-padding)] transition-[border-color] focus-within:border-(--aui-border) data-[dragging=true]:border-dashed" />
        }
      >
        <ComposerAttachments />
        <ComposerPrimitive.Input
          placeholder="Ask anything"
          className="placeholder:text-muted-foreground max-h-48 min-h-10 w-full resize-none bg-transparent px-2.5 py-1 text-base leading-6 outline-none"
          rows={1}
          autoFocus
          enterKeyHint="send"
          aria-label="Message input"
        />
        <ComposerAction />
      </ComposerPrimitive.AttachmentDropzone>
    </ComposerPrimitive.Root>
  );
}

function ComposerAction() {
  return (
    <div className="relative flex items-center justify-between">
      <ComposerAddAttachment />

      <AuiIf condition={(s) => !s.thread.isRunning}>
        <ComposerPrimitive.Send
          render={
            <TooltipIconButton
              tooltip="Send message"
              side="bottom"
              type="submit"
              variant="default"
              size="icon"
              className="size-7 rounded-full"
              style={{
                backgroundColor: "var(--accent-color)",
                color: "var(--accent-foreground)",
              }}
              aria-label="Send message"
            />
          }
        >
          <ArrowUpIcon className="size-4" />
        </ComposerPrimitive.Send>
      </AuiIf>

      <AuiIf condition={(s) => s.thread.isRunning}>
        <ComposerPrimitive.Cancel
          render={
            <Button
              type="button"
              variant="default"
              size="icon"
              className="size-7 rounded-full"
              style={{
                backgroundColor: "var(--accent-color)",
                color: "var(--accent-foreground)",
              }}
              aria-label="Stop generating"
            />
          }
        >
          <SquareIcon className="size-3.5 fill-current" />
        </ComposerPrimitive.Cancel>
      </AuiIf>
    </div>
  );
}

function UserMessage() {
  return (
    <MessagePrimitive.Root
      className="fade-in slide-in-from-bottom-1 animate-in mx-auto grid w-full max-w-[var(--thread-max-width)] auto-rows-auto grid-cols-[minmax(72px,1fr)_auto] content-start gap-y-2 px-2 duration-150"
      data-role="user"
    >
      <UserMessageAttachments />
      <div className="col-start-2 flex justify-end">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-(--aui-user-avatar)">
          <UserIcon className="size-4" />
        </div>
      </div>

      <div className="relative col-start-2 min-w-0">
        <div className="text-foreground rounded-[var(--composer-radius)] bg-(--aui-user-message) px-4 py-2 break-words">
          <MessagePrimitive.Parts />
        </div>
        <div className="absolute top-1/2 left-0 -translate-x-full -translate-y-1/2 pr-2">
          <UserActionBar />
        </div>
      </div>

      <BranchPicker className="col-span-full col-start-1 -mr-1 justify-end" />
    </MessagePrimitive.Root>
  );
}

function UserActionBar() {
  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="not-last"
      className="flex flex-col items-end"
    >
      <ActionBarPrimitive.Edit
        render={<TooltipIconButton tooltip="Edit" className="p-4" />}
      >
        <PencilIcon />
      </ActionBarPrimitive.Edit>
    </ActionBarPrimitive.Root>
  );
}

function EditComposer() {
  return (
    <MessagePrimitive.Root className="mx-auto flex w-full max-w-[var(--thread-max-width)] flex-col px-2">
      <ComposerPrimitive.Root className="ms-auto flex w-full max-w-[85%] cursor-text flex-col rounded-[var(--composer-radius)] border border-(--aui-border) bg-[var(--composer-bg)] transition-[border-color]">
        <ComposerPrimitive.Input
          className="text-foreground min-h-14 w-full resize-none bg-transparent px-4 pt-3 pb-1 text-base outline-none"
          autoFocus
        />
        <div className="mx-2.5 mb-2.5 flex items-center gap-1.5 self-end">
          <ComposerPrimitive.Cancel
            render={<Button variant="ghost" size="sm" className="h-8 px-3" />}
          >
            Cancel
          </ComposerPrimitive.Cancel>
          <ComposerPrimitive.Send
            render={<Button size="sm" className="h-8 px-3" />}
          >
            Update
          </ComposerPrimitive.Send>
        </div>
      </ComposerPrimitive.Root>
    </MessagePrimitive.Root>
  );
}

function AssistantMessage() {
  return (
    <MessagePrimitive.Root
      className="fade-in slide-in-from-bottom-1 animate-in relative mx-auto w-full max-w-[var(--thread-max-width)] px-2 duration-150"
      data-role="assistant"
    >
      <div className="flex gap-3">
        <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-(--aui-assistant-avatar)">
          <BotIcon className="size-4" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-foreground leading-relaxed break-words">
            <MessagePrimitive.Parts
              components={{
                Text: MarkdownText,
                tools: { Fallback: ToolFallback },
              }}
            />
            <MessageError />
            <AuiIf
              condition={(s) =>
                s.thread.isRunning && s.message.content.length === 0
              }
            >
              <div className="text-muted-foreground flex items-center gap-2">
                <LoaderIcon className="size-4 animate-spin" />
                <span className="text-sm">{"Thinking..."}</span>
              </div>
            </AuiIf>
          </div>

          <div className="mt-1 ml-2 flex min-h-6 items-center">
            <BranchPicker />
            <AssistantActionBar />
          </div>
        </div>
      </div>
    </MessagePrimitive.Root>
  );
}

function MessageError() {
  return (
    <MessagePrimitive.Error>
      <ErrorPrimitive.Root className="border-destructive bg-destructive/10 text-destructive dark:bg-destructive/5 mt-2 rounded-md border p-3 text-sm dark:text-red-200">
        <ErrorPrimitive.Message className="line-clamp-2" />
      </ErrorPrimitive.Root>
    </MessagePrimitive.Error>
  );
}

function AssistantActionBar() {
  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="not-last"
      className="text-muted-foreground -ml-1 flex gap-1"
    >
      <ActionBarPrimitive.Copy render={<TooltipIconButton tooltip="Copy" />}>
        <AuiIf condition={(s) => s.message.isCopied}>
          <CheckIcon />
        </AuiIf>
        <AuiIf condition={(s) => !s.message.isCopied}>
          <CopyIcon />
        </AuiIf>
      </ActionBarPrimitive.Copy>
      <ActionBarPrimitive.ExportMarkdown
        render={<TooltipIconButton tooltip="Export as Markdown" />}
      >
        <DownloadIcon />
      </ActionBarPrimitive.ExportMarkdown>
      <ActionBarPrimitive.Reload
        render={<TooltipIconButton tooltip="Refresh" />}
      >
        <RefreshCwIcon />
      </ActionBarPrimitive.Reload>

      <ActionBarPrimitive.FeedbackPositive
        render={<TooltipIconButton tooltip="Good response" />}
      >
        <ThumbsUpIcon />
      </ActionBarPrimitive.FeedbackPositive>
      <ActionBarPrimitive.FeedbackNegative
        render={<TooltipIconButton tooltip="Bad response" />}
      >
        <ThumbsDownIcon />
      </ActionBarPrimitive.FeedbackNegative>
    </ActionBarPrimitive.Root>
  );
}

function BranchPicker({ className, ...rest }: { className?: string }) {
  return (
    <BranchPickerPrimitive.Root
      hideWhenSingleBranch
      className={cn(
        "text-muted-foreground mr-2 -ml-2 inline-flex items-center text-xs",
        className,
      )}
      {...rest}
    >
      <BranchPickerPrimitive.Previous
        render={<TooltipIconButton tooltip="Previous" />}
      >
        <ChevronLeftIcon />
      </BranchPickerPrimitive.Previous>
      <span className="font-medium">
        <BranchPickerPrimitive.Number /> / <BranchPickerPrimitive.Count />
      </span>
      <BranchPickerPrimitive.Next render={<TooltipIconButton tooltip="Next" />}>
        <ChevronRightIcon />
      </BranchPickerPrimitive.Next>
    </BranchPickerPrimitive.Root>
  );
}
