import { CheckIcon, ChevronsUpDownIcon, RotateCcwIcon } from "lucide-react"
import { useEffect, useState } from "react"
import { toast } from "sonner"

import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  useConfig,
  useConnectors,
  useConnectorTools,
  useModels,
  useVectorStores,
} from "@/hooks/queries"
import type { ConnectorInfo } from "@/lib/api"
import { cn } from "@/lib/utils"
import { useSettings, type Mode } from "@/stores/settings"

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <Label>{label}</Label>
        {hint && <span className="text-muted-foreground font-mono text-xs">{hint}</span>}
      </div>
      {children}
    </div>
  )
}

function NumberField({
  label,
  value,
  min,
  max,
  onChange,
}: {
  label: string
  value: number
  min: number
  max?: number
  onChange: (v: number) => void
}) {
  return (
    <Field label={label}>
      <Input
        type="number"
        value={value}
        min={min}
        max={max}
        onChange={(e) => {
          const n = Number(e.target.value)
          if (!Number.isNaN(n)) onChange(Math.max(min, max ? Math.min(max, n) : n))
        }}
      />
    </Field>
  )
}

function ModelSection() {
  const s = useSettings()
  const models = useModels("llm")
  return (
    <div className="space-y-4">
      <Field label="Model">
        {models.isLoading ? (
          <Skeleton className="h-9 w-full" />
        ) : (
          <Select value={s.model || undefined} onValueChange={(model) => s.set({ model })}>
            <SelectTrigger className="w-full">
              <SelectValue placeholder={models.isError ? "Backend unavailable" : "Select a model"} />
            </SelectTrigger>
            <SelectContent>
              {models.data?.map((m) => (
                <SelectItem key={m.id} value={m.id}>
                  <span className="truncate">{m.id}</span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
      </Field>
      <Field label="Interaction mode">
        <ToggleGroup
          type="single"
          variant="outline"
          spacing={0}
          className="w-full"
          value={s.mode}
          onValueChange={(v) => v && s.set({ mode: v as Mode })}
        >
          <ToggleGroupItem value="chat" className="flex-1">
            LLM chat
          </ToggleGroupItem>
          <ToggleGroupItem value="agent" className="flex-1">
            Agentic
          </ToggleGroupItem>
        </ToggleGroup>
        <p className="text-muted-foreground text-xs">
          {s.mode === "chat"
            ? "Chat with a model to answer questions and generate text."
            : "Let the model use MCP tools and search your document collections."}
        </p>
      </Field>
      <div className="flex items-center justify-between">
        <Label htmlFor="stream">Stream responses</Label>
        <Switch id="stream" checked={s.stream} onCheckedChange={(stream) => s.set({ stream })} />
      </div>
    </div>
  )
}

function PromptSection() {
  const systemPrompt = useSettings((s) => s.systemPrompt)
  // Remount the editor when the applied prompt changes (e.g. reset to defaults).
  return <PromptEditor key={systemPrompt} systemPrompt={systemPrompt} />
}

function PromptEditor({ systemPrompt }: { systemPrompt: string }) {
  const set = useSettings((s) => s.set)
  const config = useConfig()
  const [draft, setDraft] = useState(systemPrompt)
  const dirty = draft !== systemPrompt
  return (
    <div className="space-y-2">
      <Textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={7} className="text-sm" />
      <div className="flex gap-2">
        <Button
          size="sm"
          disabled={!dirty}
          onClick={() => {
            set({ systemPrompt: draft })
            toast.success("System prompt updated")
          }}
        >
          Apply
        </Button>
        <Button
          size="sm"
          variant="ghost"
          disabled={!config.data || draft === config.data.defaults.system_prompt}
          onClick={() => config.data && setDraft(config.data.defaults.system_prompt)}
        >
          Restore default
        </Button>
      </div>
      <p className="text-muted-foreground text-xs">Applies to the next message.</p>
    </div>
  )
}

function ParametersSection() {
  const s = useSettings()
  return (
    <div className="space-y-4">
      <Field label="Temperature" hint={s.temperature.toFixed(2)}>
        <Slider
          min={0}
          max={2}
          step={0.05}
          value={[s.temperature]}
          onValueChange={([temperature]) => s.set({ temperature })}
        />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <NumberField
          label="Max output tokens"
          value={s.maxOutputTokens}
          min={16}
          onChange={(maxOutputTokens) => s.set({ maxOutputTokens })}
        />
        <NumberField
          label="Timeout (s)"
          value={s.timeout}
          min={10}
          max={3600}
          onChange={(timeout) => s.set({ timeout })}
        />
        <NumberField
          label="Max inference iterations"
          value={s.maxInferIters}
          min={1}
          max={100}
          onChange={(maxInferIters) => s.set({ maxInferIters })}
        />
        <NumberField
          label="Max tool calls"
          value={s.maxToolCalls}
          min={1}
          max={100}
          onChange={(maxToolCalls) => s.set({ maxToolCalls })}
        />
      </div>
      <div className="flex items-center justify-between">
        <Label htmlFor="parallel">Parallel tool calls</Label>
        <Switch
          id="parallel"
          checked={s.parallelToolCalls}
          onCheckedChange={(parallelToolCalls) => s.set({ parallelToolCalls })}
        />
      </div>
    </div>
  )
}

function ConnectorTools({ connector }: { connector: ConnectorInfo }) {
  const tools = useConnectorTools(connector.connector_id)
  return (
    <div className="space-y-1">
      <div className="text-xs font-medium">{connector.server_label}</div>
      {tools.isLoading && <Skeleton className="h-4 w-2/3" />}
      {tools.isError && <p className="text-destructive text-xs">Could not list tools</p>}
      <div className="flex flex-wrap gap-1">
        {tools.data?.map((t) => (
          <Badge key={t.name} variant="outline" className="font-mono" title={t.description ?? undefined}>
            {t.name}
          </Badge>
        ))}
      </div>
    </div>
  )
}

function VectorStorePicker() {
  const { vectorStoreIds, ragEnabled, set } = useSettings()
  const stores = useVectorStores()
  const [open, setOpen] = useState(false)
  const selected = stores.data?.filter((v) => vectorStoreIds.includes(v.id)) ?? []
  const toggle = (id: string) =>
    set({
      vectorStoreIds: vectorStoreIds.includes(id)
        ? vectorStoreIds.filter((v) => v !== id)
        : [...vectorStoreIds, id],
    })
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" className="w-full justify-between font-normal" disabled={!ragEnabled}>
          <span className="truncate">
            {selected.length ? selected.map((v) => v.name ?? v.id).join(", ") : "Select collections"}
          </span>
          <ChevronsUpDownIcon className="opacity-50" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-(--radix-popover-trigger-width) p-0" align="start">
        <Command>
          <CommandInput placeholder="Search collections…" />
          <CommandList>
            <CommandEmpty>{stores.isLoading ? "Loading…" : "No collections found."}</CommandEmpty>
            <CommandGroup>
              {stores.data?.map((v) => (
                <CommandItem key={v.id} value={`${v.name ?? ""} ${v.id}`} onSelect={() => toggle(v.id)}>
                  <CheckIcon className={cn(vectorStoreIds.includes(v.id) ? "opacity-100" : "opacity-0")} />
                  <span className="truncate">{v.name ?? v.id}</span>
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}

function AgentSection() {
  const s = useSettings()
  const connectors = useConnectors()
  const active = connectors.data?.filter((c) => s.mcpConnectors.includes(c.connector_id)) ?? []

  // Drop selections for connectors that no longer exist.
  useEffect(() => {
    if (!connectors.data) return
    const { mcpConnectors, set } = useSettings.getState()
    const known = new Set(connectors.data.map((c) => c.connector_id))
    const kept = mcpConnectors.filter((id) => known.has(id))
    if (kept.length !== mcpConnectors.length) set({ mcpConnectors: kept })
  }, [connectors.data])

  return (
    <div className="space-y-5">
      <Field label="MCP servers">
        {connectors.isLoading && <Skeleton className="h-8 w-full" />}
        {connectors.data?.length === 0 && (
          <p className="text-muted-foreground text-xs">No MCP connectors registered on the backend.</p>
        )}
        <ToggleGroup
          type="multiple"
          variant="outline"
          className="flex-wrap justify-start"
          spacing={2}
          value={s.mcpConnectors}
          onValueChange={(mcpConnectors) => s.set({ mcpConnectors })}
        >
          {connectors.data?.map((c) => (
            <ToggleGroupItem
              key={c.connector_id}
              value={c.connector_id}
              size="sm"
              className="data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
            >
              {c.server_label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </Field>
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <Label htmlFor="rag">Search document collections (RAG)</Label>
          <Switch id="rag" checked={s.ragEnabled} onCheckedChange={(ragEnabled) => s.set({ ragEnabled })} />
        </div>
        <VectorStorePicker />
      </div>
      {active.length > 0 && (
        <Field label="Active tools">
          <div className="space-y-3">
            {active.map((c) => (
              <ConnectorTools key={c.connector_id} connector={c} />
            ))}
          </div>
        </Field>
      )}
    </div>
  )
}

export function ControlPanel() {
  const mode = useSettings((s) => s.mode)
  const applyDefaults = useSettings((s) => s.applyDefaults)
  const config = useConfig()
  return (
    <div className="flex h-full flex-col">
      <Accordion
        type="multiple"
        defaultValue={["model", "agent"]}
        className="flex-1 overflow-y-auto px-4"
      >
        <AccordionItem value="model">
          <AccordionTrigger>Model</AccordionTrigger>
          <AccordionContent>
            <ModelSection />
          </AccordionContent>
        </AccordionItem>
        {mode === "agent" && (
          <AccordionItem value="agent">
            <AccordionTrigger>Tools &amp; knowledge</AccordionTrigger>
            <AccordionContent>
              <AgentSection />
            </AccordionContent>
          </AccordionItem>
        )}
        <AccordionItem value="prompt">
          <AccordionTrigger>System prompt</AccordionTrigger>
          <AccordionContent>
            <PromptSection />
          </AccordionContent>
        </AccordionItem>
        <AccordionItem value="params">
          <AccordionTrigger>Parameters</AccordionTrigger>
          <AccordionContent>
            <ParametersSection />
          </AccordionContent>
        </AccordionItem>
      </Accordion>
      <div className="border-t p-4">
        <Button
          variant="ghost"
          size="sm"
          className="w-full"
          disabled={!config.data}
          onClick={() => {
            if (config.data) {
              applyDefaults(config.data.defaults, true)
              toast.success("Settings reset to server defaults")
            }
          }}
        >
          <RotateCcwIcon /> Reset to defaults
        </Button>
      </div>
    </div>
  )
}
