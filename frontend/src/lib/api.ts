import type { components } from "@/lib/api-types"
import { readSse } from "@/lib/sse"

type Schemas = components["schemas"]

export type AppConfig = Schemas["AppConfig"]
export type UiDefaults = Schemas["UiDefaults"]
export type ModelInfo = Schemas["ModelInfo"]
export type ProviderInfo = Schemas["ProviderInfo"]
export type ConnectorInfo = Schemas["ConnectorInfo"]
export type ToolInfo = Schemas["ToolInfo"]
export type ToolParameter = Schemas["ToolParameter"]
export type VectorStoreInfo = Schemas["VectorStoreInfo"]
export type Conversation = Schemas["Conversation"]
export type ConversationSummary = Schemas["ConversationSummary"]
export type Message = Schemas["Message"]
export type Usage = Schemas["Usage"]
export type TurnSettings = Schemas["TurnSettings"]
export type IngestOptions = Schemas["IngestOptions"]
export type JobInfo = Schemas["JobInfo"]
export type JobEvent = Schemas["JobEvent"]
export type Me = Schemas["Me"]
export type Health = Schemas["Health"]

/** Tool calls, tool listings and reasoning attached to assistant messages. */
export type UiItem =
  | {
      kind: "mcp_call"
      id?: string
      name?: string
      server?: string
      arguments?: unknown
      output?: string | null
      error?: unknown
    }
  | {
      kind: "mcp_list_tools"
      id?: string
      server?: string
      tools: { name: string; description?: string | null; parameters: ToolParameter[] }[]
    }
  | { kind: "file_search"; id?: string; status?: string; queries: string[]; results: unknown[] }
  | { kind: "web_search"; id?: string; status?: string; action?: unknown }
  | { kind: "function_call"; id?: string; name?: string; arguments?: unknown }
  | { kind: "reasoning"; id?: string; text: string }
  | { kind: string; id?: string; raw?: unknown }

export type TurnEvent =
  | { type: "status"; message: string }
  | { type: "text.delta"; delta: string }
  | { type: "item"; item: UiItem }
  | { type: "usage"; usage: Usage }
  | { type: "error"; message: string }
  | { type: "done"; message: Message }

export type JobStreamEvent =
  | { type: "progress"; event: JobEvent }
  | { type: "done"; job: JobInfo }

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  let message = `${res.status} ${res.statusText}`
  try {
    const body = await res.json()
    if (typeof body?.detail === "string") message = body.detail
    else if (Array.isArray(body?.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ")
  } catch {
    /* not JSON */
  }
  return new ApiError(res.status, message)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init)
  if (!res.ok) throw await errorFrom(res)
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
}

async function* stream<T>(path: string, init: RequestInit): AsyncGenerator<T> {
  const res = await fetch(`/api${path}`, init)
  if (!res.ok) throw await errorFrom(res)
  if (!res.body) throw new ApiError(res.status, "Empty response stream")
  yield* readSse<T>(res.body)
}

export const api = {
  config: () => request<AppConfig>("/config"),
  me: () => request<Me>("/me"),
  health: () => request<Health>("/health"),

  models: (type?: "llm" | "embedding") =>
    request<ModelInfo[]>(`/models${type ? `?type=${type}` : ""}`),
  providers: (apiName?: string) =>
    request<ProviderInfo[]>(`/providers${apiName ? `?api=${encodeURIComponent(apiName)}` : ""}`),
  connectors: () => request<ConnectorInfo[]>("/connectors"),
  connectorTools: (id: string) =>
    request<ToolInfo[]>(`/connectors/${encodeURIComponent(id)}/tools`),
  vectorStores: () => request<VectorStoreInfo[]>("/vector-stores"),

  conversations: () => request<ConversationSummary[]>("/conversations"),
  conversation: (id: string) => request<Conversation>(`/conversations/${id}`),
  createConversation: (title?: string) => request<Conversation>("/conversations", json("POST", { title })),
  renameConversation: (id: string, title: string) =>
    request<Conversation>(`/conversations/${id}`, json("PATCH", { title })),
  deleteConversation: (id: string) => request<void>(`/conversations/${id}`, { method: "DELETE" }),
  importConversation: (file: File) => {
    const form = new FormData()
    form.append("file", file)
    return request<Conversation>("/conversations/import", { method: "POST", body: form })
  },
  exportUrl: (id: string, format: "md" | "json") => `/api/conversations/${id}/export.${format}`,

  sendTurn: (
    id: string,
    message: string,
    settings: TurnSettings,
    files: File[],
    signal?: AbortSignal,
  ) => {
    const form = new FormData()
    form.append("message", message)
    form.append("settings", JSON.stringify(settings))
    for (const f of files) form.append("files", f)
    return stream<TurnEvent>(`/conversations/${id}/turns`, { method: "POST", body: form, signal })
  },

  startIngest: (options: IngestOptions, files: File[]) => {
    const form = new FormData()
    form.append("options", JSON.stringify(options))
    for (const f of files) form.append("files", f)
    return request<JobInfo>("/ingest", { method: "POST", body: form })
  },
  ingestJobs: () => request<JobInfo[]>("/ingest"),
  followIngest: (jobId: string, after = -1, signal?: AbortSignal) =>
    stream<JobStreamEvent>(`/ingest/${jobId}/events?after=${after}`, { method: "GET", signal }),
}
