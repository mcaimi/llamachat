import { AlertCircleIcon, FileTextIcon, ImageIcon, Loader2Icon, SparklesIcon } from "lucide-react"

import { InferenceStack } from "@/components/chat/inference-stack"
import { Markdown } from "@/components/chat/markdown"
import { Alert, AlertDescription } from "@/components/ui/alert"
import type { UiItem, Usage } from "@/lib/api"
import { cn } from "@/lib/utils"

export interface AttachmentView {
  name: string
  kind: "image" | "document"
  previewUrl?: string
}

function Attachments({ items }: { items: AttachmentView[] }) {
  if (items.length === 0) return null
  return (
    <div className="flex flex-wrap justify-end gap-2">
      {items.map((a, i) =>
        a.previewUrl ? (
          <img
            key={i}
            src={a.previewUrl}
            alt={a.name}
            className="max-h-40 rounded-lg border object-cover"
          />
        ) : (
          <span
            key={i}
            className="bg-background text-muted-foreground inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs"
          >
            {a.kind === "image" ? <ImageIcon className="size-3.5" /> : <FileTextIcon className="size-3.5" />}
            {a.name}
          </span>
        ),
      )}
    </div>
  )
}

export function UserMessage({ content, attachments = [] }: { content: string; attachments?: AttachmentView[] }) {
  return (
    <div className="flex flex-col items-end gap-2">
      <Attachments items={attachments} />
      {content && (
        <div className="bg-muted max-w-[85%] rounded-2xl rounded-br-sm px-4 py-2.5 whitespace-pre-wrap">
          {content}
        </div>
      )}
    </div>
  )
}

export function AssistantMessage({
  content,
  items = [],
  usage,
  error,
  interrupted,
  status,
  streaming,
}: {
  content: string
  items?: UiItem[]
  usage?: Usage | null
  error?: string | null
  interrupted?: boolean
  status?: string
  streaming?: boolean
}) {
  const waiting = streaming && !content && !error
  return (
    <div className="flex gap-3">
      <div className="bg-primary text-primary-foreground mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-full">
        <SparklesIcon className="size-3.5" />
      </div>
      <div className="min-w-0 flex-1 space-y-3">
        {(waiting || status) && (
          <div className="text-muted-foreground flex items-center gap-2 text-sm">
            <Loader2Icon className="size-4 animate-spin" />
            {status ?? (items.length > 0 ? "Working…" : "Thinking…")}
          </div>
        )}
        {content && (
          <Markdown className={cn(streaming && "streaming-caret")}>{content}</Markdown>
        )}
        {error && (
          <Alert variant="destructive">
            <AlertCircleIcon />
            <AlertDescription className="break-words">{error}</AlertDescription>
          </Alert>
        )}
        {interrupted && <p className="text-muted-foreground text-xs italic">Response stopped.</p>}
        <InferenceStack items={items} usage={usage} />
      </div>
    </div>
  )
}
