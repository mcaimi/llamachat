import type { QueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { create } from "zustand"

import { keys } from "@/hooks/queries"
import { api, type Message, type TurnSettings, type UiItem, type Usage } from "@/lib/api"

/** A turn in flight. Kept outside components so it survives navigation. */
export interface PendingTurn {
  /** Persisted messages before this turn; later ones belong to the turn itself. */
  baseCount: number
  userText: string
  attachments: { name: string; kind: "image" | "document"; previewUrl?: string }[]
  text: string
  items: UiItem[]
  status?: string
  error?: string
  usage?: Usage
  controller: AbortController
}

interface TurnsState {
  turns: Record<string, PendingTurn>
  send: (args: {
    queryClient: QueryClient
    conversationId: string
    text: string
    files: File[]
    settings: TurnSettings
    imageFormats: string[]
  }) => Promise<void>
  stop: (conversationId: string) => void
}

const ext = (name: string) => name.split(".").pop()?.toLowerCase() ?? ""

export const useTurns = create<TurnsState>()((set, get) => {
  const patch = (id: string, update: Partial<PendingTurn> | ((t: PendingTurn) => Partial<PendingTurn>)) =>
    set((state) => {
      const current = state.turns[id]
      if (!current) return state
      const next = typeof update === "function" ? update(current) : update
      return { turns: { ...state.turns, [id]: { ...current, ...next } } }
    })

  return {
    turns: {},

    stop: (id) => get().turns[id]?.controller.abort(),

    send: async ({ queryClient, conversationId: id, text, files, settings, imageFormats }) => {
      if (get().turns[id]) return
      const controller = new AbortController()
      const attachments = files.map((f) => {
        const isImage = imageFormats.includes(ext(f.name))
        return {
          name: f.name,
          kind: (isImage ? "image" : "document") as "image" | "document",
          previewUrl: isImage ? URL.createObjectURL(f) : undefined,
        }
      })
      const cached = queryClient.getQueryData<{ messages: Message[] }>(keys.conversation(id))
      const baseCount = cached?.messages.length ?? 0
      set((s) => ({
        turns: {
          ...s.turns,
          [id]: { baseCount, userText: text, attachments, text: "", items: [], controller },
        },
      }))

      let finalMessage: Message | undefined
      let first = true
      try {
        for await (const ev of api.sendTurn(id, text, settings, files, controller.signal)) {
          if (first) {
            // The user message (and a new title) is persisted before the reply starts.
            first = false
            void queryClient.invalidateQueries({ queryKey: keys.conversations, exact: true })
          }
          switch (ev.type) {
            case "status":
              patch(id, { status: ev.message })
              break
            case "text.delta":
              patch(id, (t) => ({ text: t.text + ev.delta, status: undefined }))
              break
            case "item":
              patch(id, (t) => ({ items: [...t.items, ev.item] }))
              break
            case "usage":
              patch(id, { usage: ev.usage })
              break
            case "error":
              patch(id, { error: ev.message, status: undefined })
              break
            case "done":
              finalMessage = ev.message
              break
          }
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          patch(id, { error: err instanceof Error ? err.message : String(err) })
        }
      } finally {
        await Promise.all([
          queryClient.refetchQueries({ queryKey: keys.conversation(id) }),
          queryClient.invalidateQueries({ queryKey: keys.conversations, exact: true }),
        ])
        const pending = get().turns[id]
        // Request-level failures leave nothing persisted: surface them as a toast.
        if (pending?.error && !finalMessage && !controller.signal.aborted) {
          toast.error(pending.error)
        }
        pending?.attachments.forEach((a) => a.previewUrl && URL.revokeObjectURL(a.previewUrl))
        set((s) => {
          const rest = { ...s.turns }
          delete rest[id]
          return { turns: rest }
        })
      }
    },
  }
})
