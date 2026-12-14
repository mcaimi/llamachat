import { describe, expect, it } from "vitest"

import { toTurnSettings, type ChatSettings } from "@/stores/settings"

const base: ChatSettings = {
  model: "m",
  mode: "chat",
  systemPrompt: "p",
  stream: true,
  temperature: 0.5,
  maxOutputTokens: 100,
  maxInferIters: 3,
  maxToolCalls: 2,
  parallelToolCalls: false,
  timeout: 60,
  mcpConnectors: ["mcp::a"],
  ragEnabled: true,
  vectorStoreIds: ["vs_1"],
}

describe("toTurnSettings", () => {
  it("drops tools in chat mode", () => {
    const t = toTurnSettings(base)
    expect(t.mcp_connectors).toEqual([])
    expect(t.vector_store_ids).toEqual([])
    expect(t.max_output_tokens).toBe(100)
  })

  it("sends tools in agent mode and respects the RAG switch", () => {
    expect(toTurnSettings({ ...base, mode: "agent" }).vector_store_ids).toEqual(["vs_1"])
    const noRag = toTurnSettings({ ...base, mode: "agent", ragEnabled: false })
    expect(noRag.mcp_connectors).toEqual(["mcp::a"])
    expect(noRag.vector_store_ids).toEqual([])
  })
})
