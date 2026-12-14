import { useQuery } from "@tanstack/react-query"

import { api } from "@/lib/api"

export const keys = {
  config: ["config"] as const,
  me: ["me"] as const,
  health: ["health"] as const,
  models: (type?: string) => ["models", type ?? "all"] as const,
  providers: (apiName?: string) => ["providers", apiName ?? "all"] as const,
  connectors: ["connectors"] as const,
  connectorTools: (id: string) => ["connectors", id, "tools"] as const,
  vectorStores: ["vector-stores"] as const,
  conversations: ["conversations"] as const,
  conversation: (id: string) => ["conversations", id] as const,
  jobs: ["ingest-jobs"] as const,
}

export const useConfig = () =>
  useQuery({ queryKey: keys.config, queryFn: api.config, staleTime: Infinity })

export const useMe = () => useQuery({ queryKey: keys.me, queryFn: api.me, staleTime: Infinity })

export const useHealth = () =>
  useQuery({ queryKey: keys.health, queryFn: api.health, refetchInterval: 30_000 })

export const useModels = (type?: "llm" | "embedding") =>
  useQuery({ queryKey: keys.models(type), queryFn: () => api.models(type), staleTime: 60_000 })

export const useProviders = (apiName?: string) =>
  useQuery({
    queryKey: keys.providers(apiName),
    queryFn: () => api.providers(apiName),
    staleTime: 60_000,
  })

export const useConnectors = (enabled = true) =>
  useQuery({ queryKey: keys.connectors, queryFn: api.connectors, enabled, staleTime: 60_000 })

export const useConnectorTools = (id: string, enabled = true) =>
  useQuery({
    queryKey: keys.connectorTools(id),
    queryFn: () => api.connectorTools(id),
    enabled,
    staleTime: 60_000,
    retry: false,
  })

export const useVectorStores = (enabled = true) =>
  useQuery({ queryKey: keys.vectorStores, queryFn: api.vectorStores, enabled })

export const useConversations = () =>
  useQuery({ queryKey: keys.conversations, queryFn: api.conversations })

export const useConversation = (id: string | undefined) =>
  useQuery({
    queryKey: keys.conversation(id ?? ""),
    queryFn: () => api.conversation(id!),
    enabled: !!id,
    retry: (count, err) => (err as { status?: number }).status !== 404 && count < 2,
  })
