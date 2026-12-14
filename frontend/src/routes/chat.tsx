import { useQueryClient } from "@tanstack/react-query"
import { SlidersHorizontalIcon } from "lucide-react"
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { useNavigate, useParams } from "react-router"
import { toast } from "sonner"

import { AssistantMessage, UserMessage } from "@/components/chat/message"
import { Composer } from "@/components/chat/composer"
import { ControlPanel } from "@/components/control-panel"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet"
import { SidebarTrigger } from "@/components/ui/sidebar"
import { Skeleton } from "@/components/ui/skeleton"
import { keys, useConfig, useConversation, useModels } from "@/hooks/queries"
import { api, type UiItem } from "@/lib/api"
import { toTurnSettings, useSettings } from "@/stores/settings"
import { useTurns } from "@/stores/turns"

/** Keep the selected model valid once the model list is known. */
function useEnsureModel() {
  const models = useModels("llm")
  const config = useConfig()
  const { model, set } = useSettings()
  useEffect(() => {
    const ids = models.data?.map((m) => m.id)
    if (!ids?.length || ids.includes(model)) return
    const preferred = config.data?.defaults.model
    set({ model: preferred && ids.includes(preferred) ? preferred : ids[0] })
  }, [models.data, config.data, model, set])
  return models
}

function shortModel(id: string) {
  return id.split("/").pop() ?? id
}

function EmptyState() {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
      <img src="/logo.png" alt="" className="size-14 object-contain opacity-90" />
      <h1 className="text-2xl font-semibold tracking-tight">How can I help?</h1>
      <p className="text-muted-foreground max-w-md text-sm">
        Chat with a model, attach images or documents, or switch to agentic mode to use MCP tools
        and your document collections.
      </p>
    </div>
  )
}

export function ChatPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const config = useConfig()
  const models = useEnsureModel()
  const conversation = useConversation(id)
  const settings = useSettings()
  const pending = useTurns((s) => (id ? s.turns[id] : undefined))
  const send = useTurns((s) => s.send)
  const stop = useTurns((s) => s.stop)
  const scrollRef = useRef<HTMLDivElement>(null)
  const stickToBottom = useRef(true)

  useEffect(() => {
    if (conversation.error && (conversation.error as { status?: number }).status === 404) {
      toast.error("Conversation not found")
      navigate("/", { replace: true })
    }
  }, [conversation.error, navigate])

  useEffect(() => {
    stickToBottom.current = true
  }, [id])

  const [creating, setCreating] = useState(false)
  const allMessages = conversation.data?.messages ?? []
  // While a turn is in flight its messages are rendered from the pending state.
  const messages = pending ? allMessages.slice(0, pending.baseCount) : allMessages

  useLayoutEffect(() => {
    const el = scrollRef.current
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight
  }, [messages.length, pending?.text, pending?.items.length, pending?.status, id])

  const onScroll = () => {
    const el = scrollRef.current
    if (el) stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
  }

  const handleSend = async (text: string, files: File[]) => {
    if (!config.data || creating) return
    stickToBottom.current = true
    let convId = id
    if (!convId) {
      setCreating(true)
      try {
        const conv = await api.createConversation()
        convId = conv.id
        queryClient.setQueryData(keys.conversation(conv.id), conv)
        queryClient.invalidateQueries({ queryKey: keys.conversations, exact: true })
        navigate(`/c/${conv.id}`)
      } catch (e) {
        toast.error(e instanceof Error ? e.message : String(e))
        return
      } finally {
        setCreating(false)
      }
    }
    void send({
      queryClient,
      conversationId: convId,
      text,
      files,
      settings: toTurnSettings(useSettings.getState()),
      imageFormats: config.data.supported_img_formats,
    })
  }

  const noModel = !settings.model
  const disabledReason = models.isError
    ? "The AI backend is unavailable"
    : noModel
      ? "No model available"
      : undefined
  const showEmpty = !id || (conversation.isSuccess && messages.length === 0 && !pending)

  return (
    <div className="flex h-svh flex-col">
      <header className="bg-background/80 sticky top-0 z-10 flex h-14 shrink-0 items-center gap-2 border-b px-3 backdrop-blur">
        <SidebarTrigger />
        <Separator orientation="vertical" className="mx-1 data-[orientation=vertical]:h-5" />
        <h2 className="min-w-0 flex-1 truncate text-sm font-medium">
          {id ? (conversation.data?.title ?? "") : "New chat"}
        </h2>
        <div className="hidden items-center gap-1.5 sm:flex">
          {settings.model && (
            <Badge variant="secondary" className="max-w-56 truncate font-mono" title={settings.model}>
              {shortModel(settings.model)}
            </Badge>
          )}
          <Badge variant={settings.mode === "agent" ? "default" : "outline"}>
            {settings.mode === "agent" ? "Agentic" : "Chat"}
          </Badge>
          {settings.mode === "agent" && settings.mcpConnectors.length > 0 && (
            <Badge variant="outline">{settings.mcpConnectors.length} MCP</Badge>
          )}
          {settings.mode === "agent" && settings.ragEnabled && settings.vectorStoreIds.length > 0 && (
            <Badge variant="outline">RAG</Badge>
          )}
        </div>
        <Sheet>
          <SheetTrigger asChild>
            <Button variant="ghost" size="icon" aria-label="Open control panel">
              <SlidersHorizontalIcon />
            </Button>
          </SheetTrigger>
          <SheetContent className="w-full gap-0 sm:max-w-md">
            <SheetHeader className="border-b">
              <SheetTitle>Control panel</SheetTitle>
              <SheetDescription>Model, tools and inference settings for your next message.</SheetDescription>
            </SheetHeader>
            <ControlPanel />
          </SheetContent>
        </Sheet>
      </header>

      <div ref={scrollRef} onScroll={onScroll} className="flex flex-1 flex-col overflow-y-auto">
        {showEmpty ? (
          <EmptyState />
        ) : (
          <div className="mx-auto w-full max-w-3xl space-y-8 px-4 py-8">
            {conversation.isLoading && (
              <div className="space-y-4">
                <Skeleton className="ml-auto h-10 w-1/2" />
                <Skeleton className="h-24 w-full" />
              </div>
            )}
            {messages.map((m, i) =>
              m.role === "user" ? (
                <UserMessage key={i} content={m.content} attachments={m.attachments} />
              ) : m.role === "assistant" ? (
                <AssistantMessage
                  key={i}
                  content={m.content}
                  items={(m.items ?? []) as UiItem[]}
                  usage={m.usage}
                  error={m.error}
                  interrupted={m.interrupted}
                />
              ) : null,
            )}
            {pending && (
              <>
                <UserMessage content={pending.userText} attachments={pending.attachments} />
                <AssistantMessage
                  content={pending.text}
                  items={pending.items}
                  usage={pending.usage}
                  error={pending.error}
                  status={pending.status}
                  streaming
                />
              </>
            )}
          </div>
        )}
      </div>

      <div className="mx-auto w-full max-w-3xl px-4 pb-4">
        <Composer
          onSend={handleSend}
          onStop={() => id && stop(id)}
          busy={!!pending || creating}
          disabled={!config.data || noModel}
          disabledReason={disabledReason}
          imageFormats={config.data?.supported_img_formats ?? []}
          documentFormats={config.data?.supported_data_formats ?? []}
        />
        <p className="text-muted-foreground mt-2 text-center text-xs">
          AI responses can be inaccurate. Verify important information.
        </p>
      </div>
    </div>
  )
}
