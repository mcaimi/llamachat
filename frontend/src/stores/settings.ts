import { create } from "zustand"
import { persist } from "zustand/middleware"

import type { TurnSettings, UiDefaults } from "@/lib/api"

export type Mode = "chat" | "agent"

export interface ChatSettings {
  model: string
  mode: Mode
  systemPrompt: string
  stream: boolean
  temperature: number
  maxOutputTokens: number
  maxInferIters: number
  maxToolCalls: number
  parallelToolCalls: boolean
  timeout: number
  mcpConnectors: string[]
  ragEnabled: boolean
  vectorStoreIds: string[]
}

interface SettingsState extends ChatSettings {
  /** Server defaults have been applied at least once. */
  hydratedFromServer: boolean
  set: (patch: Partial<ChatSettings>) => void
  applyDefaults: (defaults: UiDefaults, force?: boolean) => void
}

const fromDefaults = (d: UiDefaults): Partial<ChatSettings> => ({
  model: d.model,
  systemPrompt: d.system_prompt,
  stream: d.stream,
  temperature: d.temperature,
  maxOutputTokens: d.max_output_tokens,
  maxInferIters: d.max_infer_iters,
  maxToolCalls: d.max_tool_calls,
  parallelToolCalls: d.parallel_tool_calls,
  timeout: d.timeout,
})

export const useSettings = create<SettingsState>()(
  persist(
    (set, get) => ({
      model: "",
      mode: "chat",
      systemPrompt: "",
      stream: true,
      temperature: 0.8,
      maxOutputTokens: 1024,
      maxInferIters: 5,
      maxToolCalls: 5,
      parallelToolCalls: false,
      timeout: 120,
      mcpConnectors: [],
      ragEnabled: false,
      vectorStoreIds: [],
      hydratedFromServer: false,
      set: (patch) => set(patch),
      applyDefaults: (defaults, force = false) => {
        if (get().hydratedFromServer && !force) return
        set({ ...fromDefaults(defaults), hydratedFromServer: true })
      },
    }),
    { name: "llamachat.settings", version: 1 },
  ),
)

export function toTurnSettings(s: ChatSettings): TurnSettings {
  const agent = s.mode === "agent"
  return {
    model: s.model,
    mode: s.mode,
    system_prompt: s.systemPrompt,
    stream: s.stream,
    temperature: s.temperature,
    max_output_tokens: s.maxOutputTokens,
    max_infer_iters: s.maxInferIters,
    max_tool_calls: s.maxToolCalls,
    parallel_tool_calls: s.parallelToolCalls,
    timeout: s.timeout,
    mcp_connectors: agent ? s.mcpConnectors : [],
    vector_store_ids: agent && s.ragEnabled ? s.vectorStoreIds : [],
  }
}
