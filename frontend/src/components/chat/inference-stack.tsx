import {
  BrainIcon,
  ChevronRightIcon,
  FileSearchIcon,
  GlobeIcon,
  ListTreeIcon,
  WrenchIcon,
  type LucideIcon,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import type { UiItem, Usage } from "@/lib/api"
import { cn } from "@/lib/utils"

function asText(value: unknown): string {
  if (value === undefined || value === null) return ""
  if (typeof value === "string") return value
  return JSON.stringify(value, null, 2)
}

function CodeBlock({ value, label }: { value: unknown; label?: string }) {
  const text = asText(value)
  if (!text) return null
  return (
    <div className="space-y-1">
      {label && <div className="text-muted-foreground text-xs font-medium">{label}</div>}
      <pre className="bg-muted max-h-72 overflow-auto rounded-md p-2 font-mono text-xs whitespace-pre-wrap break-all">
        {text}
      </pre>
    </div>
  )
}

function describe(item: UiItem): { icon: LucideIcon; title: string; subtitle?: string; failed?: boolean } {
  const i = item as Record<string, unknown>
  switch (item.kind) {
    case "mcp_call":
      return {
        icon: WrenchIcon,
        title: String(i.name ?? "tool call"),
        subtitle: i.server as string | undefined,
        failed: !!i.error,
      }
    case "mcp_list_tools":
      return {
        icon: ListTreeIcon,
        title: `Listed ${(i.tools as unknown[]).length} tools`,
        subtitle: i.server as string | undefined,
      }
    case "file_search":
      return { icon: FileSearchIcon, title: "File search", subtitle: (i.queries as string[]).join(", ") }
    case "web_search":
      return { icon: GlobeIcon, title: "Web search", subtitle: i.status as string | undefined }
    case "function_call":
      return { icon: WrenchIcon, title: String(i.name ?? "function call") }
    case "reasoning":
      return { icon: BrainIcon, title: "Reasoning" }
    default:
      return { icon: WrenchIcon, title: item.kind }
  }
}

function ItemBody({ item }: { item: UiItem }) {
  const i = item as Record<string, unknown>
  switch (item.kind) {
    case "mcp_call":
      return (
        <>
          <CodeBlock label="Arguments" value={i.arguments} />
          <CodeBlock label="Output" value={i.output} />
          <CodeBlock label="Error" value={i.error} />
        </>
      )
    case "mcp_list_tools":
      return (
        <ul className="space-y-2">
          {(i.tools as { name: string; description?: string | null; parameters: { name: string; type: string }[] }[]).map(
            (t) => (
              <li key={t.name} className="text-xs">
                <span className="font-mono font-medium">{t.name}</span>
                {t.parameters.length > 0 && (
                  <span className="text-muted-foreground font-mono">
                    ({t.parameters.map((p) => `${p.name}: ${p.type}`).join(", ")})
                  </span>
                )}
                {t.description && (
                  <p className="text-muted-foreground mt-0.5 line-clamp-3 whitespace-pre-line">{t.description}</p>
                )}
              </li>
            ),
          )}
        </ul>
      )
    case "file_search":
      return <CodeBlock label="Results" value={i.results} />
    case "web_search":
      return <CodeBlock label="Action" value={i.action} />
    case "function_call":
      return <CodeBlock label="Arguments" value={i.arguments} />
    case "reasoning":
      return <p className="text-muted-foreground text-sm whitespace-pre-wrap">{String(i.text || "—")}</p>
    default:
      return <CodeBlock value={i.raw} />
  }
}

function ItemRow({ item }: { item: UiItem }) {
  const { icon: Icon, title, subtitle, failed } = describe(item)
  return (
    <Collapsible className="group/item rounded-md border">
      <CollapsibleTrigger className="hover:bg-muted/50 flex w-full items-center gap-2 px-3 py-2 text-left text-sm">
        <ChevronRightIcon className="size-3.5 shrink-0 transition-transform group-data-[state=open]/item:rotate-90" />
        <Icon className={cn("size-4 shrink-0", failed ? "text-destructive" : "text-muted-foreground")} />
        <span className="truncate font-medium">{title}</span>
        {subtitle && <span className="text-muted-foreground truncate text-xs">{subtitle}</span>}
        {failed && (
          <Badge variant="destructive" className="ml-auto">
            error
          </Badge>
        )}
      </CollapsibleTrigger>
      <CollapsibleContent className="space-y-2 border-t px-3 py-2">
        <ItemBody item={item} />
      </CollapsibleContent>
    </Collapsible>
  )
}

export function UsageBadges({ usage }: { usage?: Usage | null }) {
  if (!usage) return null
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {usage.input_tokens != null && <Badge variant="secondary">in {usage.input_tokens}</Badge>}
      {usage.output_tokens != null && <Badge variant="secondary">out {usage.output_tokens}</Badge>}
      {usage.total_tokens != null && <Badge variant="outline">total {usage.total_tokens}</Badge>}
    </div>
  )
}

export function InferenceStack({
  items,
  usage,
  defaultOpen = false,
}: {
  items: UiItem[]
  usage?: Usage | null
  defaultOpen?: boolean
}) {
  if (items.length === 0 && !usage) return null
  return (
    <Collapsible defaultOpen={defaultOpen} className="group/stack">
      <div className="flex flex-wrap items-center gap-2">
        {items.length > 0 && (
          <CollapsibleTrigger className="text-muted-foreground hover:text-foreground flex items-center gap-1 text-xs font-medium">
            <ChevronRightIcon className="size-3.5 transition-transform group-data-[state=open]/stack:rotate-90" />
            Inference stack · {items.length} step{items.length === 1 ? "" : "s"}
          </CollapsibleTrigger>
        )}
        <UsageBadges usage={usage} />
      </div>
      <CollapsibleContent className="mt-2 space-y-1.5">
        {items.map((item, idx) => (
          <ItemRow key={item.id ?? idx} item={item} />
        ))}
      </CollapsibleContent>
    </Collapsible>
  )
}
