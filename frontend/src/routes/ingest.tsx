import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import {
  CheckCircle2Icon,
  ChevronRightIcon,
  FileTextIcon,
  Loader2Icon,
  UploadCloudIcon,
  XCircleIcon,
  XIcon,
} from "lucide-react"
import { useEffect, useRef, useState, type DragEvent } from "react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Progress } from "@/components/ui/progress"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { SidebarTrigger } from "@/components/ui/sidebar"
import { Switch } from "@/components/ui/switch"
import { keys, useConfig, useModels, useProviders, useVectorStores } from "@/hooks/queries"
import { api, type IngestOptions, type JobInfo } from "@/lib/api"
import { cn } from "@/lib/utils"

const ext = (name: string) => name.split(".").pop()?.toLowerCase() ?? ""

function formatBytes(n: number) {
  if (n < 1024) return `${n} B`
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 ** 2).toFixed(1)} MB`
}

function Dropzone({
  files,
  setFiles,
  formats,
}: {
  files: File[]
  setFiles: (f: File[]) => void
  formats: string[]
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const add = (list: FileList) => {
    const incoming = Array.from(list)
    const bad = incoming.filter((f) => !formats.includes(ext(f.name)))
    if (bad.length) toast.error(`Unsupported: ${bad.map((f) => f.name).join(", ")}`)
    setFiles([...files, ...incoming.filter((f) => formats.includes(ext(f.name)))])
  }
  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    add(e.dataTransfer.files)
  }
  return (
    <div className="space-y-3">
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          "hover:bg-muted/50 flex w-full flex-col items-center gap-2 rounded-lg border border-dashed p-8 text-center transition",
          dragging && "border-primary bg-muted/50",
        )}
      >
        <UploadCloudIcon className="text-muted-foreground size-8" />
        <span className="text-sm font-medium">Drop documents here or click to browse</span>
        <span className="text-muted-foreground text-xs">{formats.map((f) => `.${f}`).join(" ")}</span>
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        hidden
        accept={formats.map((f) => `.${f}`).join(",")}
        onChange={(e) => {
          if (e.target.files) add(e.target.files)
          e.target.value = ""
        }}
      />
      {files.length > 0 && (
        <ul className="divide-y rounded-md border">
          {files.map((f, i) => (
            <li key={`${f.name}-${i}`} className="flex items-center gap-2 px-3 py-2 text-sm">
              <FileTextIcon className="text-muted-foreground size-4 shrink-0" />
              <span className="min-w-0 flex-1 truncate">{f.name}</span>
              <span className="text-muted-foreground text-xs">{formatBytes(f.size)}</span>
              <Button
                variant="ghost"
                size="icon"
                className="size-7"
                aria-label={`Remove ${f.name}`}
                onClick={() => setFiles(files.filter((_, j) => j !== i))}
              >
                <XIcon />
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function JobCard({ initial }: { initial: JobInfo }) {
  const queryClient = useQueryClient()
  const [job, setJob] = useState(initial)
  const finished = job.status === "succeeded" || job.status === "failed"

  useEffect(() => {
    if (initial.status === "succeeded" || initial.status === "failed") return
    const controller = new AbortController()
    ;(async () => {
      try {
        const lastSeq = initial.events.at(-1)?.seq ?? -1
        for await (const ev of api.followIngest(initial.id, lastSeq, controller.signal)) {
          if (ev.type === "progress") {
            setJob((j) => ({ ...j, status: "running", events: [...j.events, ev.event] }))
          } else {
            setJob(ev.job)
            queryClient.invalidateQueries({ queryKey: keys.vectorStores })
            if (ev.job.status === "succeeded") toast.success(ev.job.events.at(-1)?.message ?? "Ingestion complete")
            else toast.error(`Ingestion failed: ${ev.job.error}`)
          }
        }
      } catch (e) {
        if (!controller.signal.aborted) toast.error(e instanceof Error ? e.message : String(e))
      }
    })()
    return () => controller.abort()
  }, [initial.id]) // eslint-disable-line react-hooks/exhaustive-deps

  const last = job.events.at(-1)
  const stages = ["convert", "chunk", "store", "embed", "done"]
  const stageIdx = last ? Math.max(0, stages.indexOf(last.stage)) : 0
  const overall = finished
    ? 100
    : Math.round(((stageIdx + (last?.progress ?? 0)) / stages.length) * 100)

  return (
    <Card size="sm">
      <CardHeader>
        <div className="flex items-center gap-2">
          {job.status === "succeeded" ? (
            <CheckCircle2Icon className="size-4 text-emerald-500" />
          ) : job.status === "failed" ? (
            <XCircleIcon className="text-destructive size-4" />
          ) : (
            <Loader2Icon className="size-4 animate-spin" />
          )}
          <CardTitle className="truncate text-sm">{job.files.join(", ")}</CardTitle>
        </div>
        <CardDescription>{new Date(job.created_at).toLocaleString()}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {!finished && <Progress value={overall} />}
        <p className={cn("text-sm", job.status === "failed" && "text-destructive")}>
          {job.status === "failed" ? job.error : (last?.message ?? "Queued…")}
        </p>
        {job.result && (
          <div className="flex flex-wrap gap-1.5">
            <Badge variant="secondary">{String(job.result.vector_store_name)}</Badge>
            <Badge variant="outline">{String(job.result.documents)} documents</Badge>
            <Badge variant="outline">{String(job.result.chunks)} chunks</Badge>
          </div>
        )}
        {job.events.length > 0 && (
          <Collapsible className="group/log">
            <CollapsibleTrigger className="text-muted-foreground hover:text-foreground flex items-center gap-1 text-xs">
              <ChevronRightIcon className="size-3.5 transition-transform group-data-[state=open]/log:rotate-90" />
              Log
            </CollapsibleTrigger>
            <CollapsibleContent>
              <ol className="text-muted-foreground mt-2 space-y-0.5 font-mono text-xs">
                {job.events.map((e) => (
                  <li key={e.seq}>
                    <span className="text-foreground">{e.stage}</span> {e.message}
                  </li>
                ))}
              </ol>
            </CollapsibleContent>
          </Collapsible>
        )}
      </CardContent>
    </Card>
  )
}

export function IngestPage() {
  const queryClient = useQueryClient()
  const config = useConfig()
  const providers = useProviders("vector_io")
  const embeddingModels = useModels("embedding")
  const stores = useVectorStores()
  const jobs = useQuery({ queryKey: keys.jobs, queryFn: api.ingestJobs })

  const [files, setFiles] = useState<File[]>([])
  const [providerId, setProviderId] = useState("")
  const [embeddingModel, setEmbeddingModel] = useState("")
  const [target, setTarget] = useState<"existing" | "new">("new")
  const [storeId, setStoreId] = useState("")
  const [newName, setNewName] = useState("rag_vector_db")
  const [doOcr, setDoOcr] = useState(false)
  const [doTables, setDoTables] = useState(true)
  const [pdfBackend, setPdfBackend] = useState<IngestOptions["pdf_backend"]>("pypdfium")

  // Fall back to the first available option until the user picks one.
  const providerChoice = providerId || providers.data?.[0]?.provider_id || ""
  const embeddingChoice = embeddingModel || embeddingModels.data?.[0]?.id || ""
  const storeChoice = storeId || stores.data?.[0]?.id || ""

  const selectedStore = stores.data?.find((s) => s.id === storeChoice)

  const start = useMutation({
    mutationFn: () =>
      api.startIngest(
        {
          provider_id: providerChoice,
          embedding_model:
            target === "existing" && selectedStore?.embedding_model
              ? selectedStore.embedding_model
              : embeddingChoice,
          vector_store_id: target === "existing" ? storeChoice : null,
          new_collection_name: target === "new" ? newName.trim() : null,
          do_ocr: doOcr,
          do_table_structure: doTables,
          pdf_backend: pdfBackend,
        },
        files,
      ),
    onSuccess: (job) => {
      queryClient.setQueryData<JobInfo[]>(keys.jobs, (prev) => [job, ...(prev ?? [])])
      setFiles([])
    },
    onError: (e) => toast.error(e.message),
  })

  const canStart =
    files.length > 0 &&
    !!providerChoice &&
    (target === "existing" ? !!storeChoice : !!newName.trim() && !!embeddingChoice) &&
    !start.isPending

  return (
    <div className="flex h-svh flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b px-3">
        <SidebarTrigger />
        <Separator orientation="vertical" className="mx-1 data-[orientation=vertical]:h-5" />
        <h2 className="text-sm font-medium">Document collections</h2>
      </header>
      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto grid w-full max-w-6xl gap-6 p-4 lg:grid-cols-[1fr_360px]">
          <Card>
            <CardHeader>
              <CardTitle>Ingest documents</CardTitle>
              <CardDescription>
                Documents are converted with Docling, chunked, embedded and stored in a vector store
                collection that agentic chats can search.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <Dropzone files={files} setFiles={setFiles} formats={config.data?.supported_data_formats ?? []} />

              <div className="space-y-3">
                <Label>Collection</Label>
                <RadioGroup
                  value={target}
                  onValueChange={(v) => setTarget(v as "existing" | "new")}
                  className="grid gap-3 sm:grid-cols-2"
                >
                  <Label className="has-data-[state=checked]:border-primary flex items-start gap-3 rounded-lg border p-3 font-normal">
                    <RadioGroupItem value="new" />
                    <div className="space-y-1">
                      <div className="font-medium">New collection</div>
                      <div className="text-muted-foreground text-xs">Register a new vector store</div>
                    </div>
                  </Label>
                  <Label
                    className={cn(
                      "has-data-[state=checked]:border-primary flex items-start gap-3 rounded-lg border p-3 font-normal",
                      !stores.data?.length && "opacity-50",
                    )}
                  >
                    <RadioGroupItem value="existing" disabled={!stores.data?.length} />
                    <div className="space-y-1">
                      <div className="font-medium">Existing collection</div>
                      <div className="text-muted-foreground text-xs">
                        {stores.data?.length ? "Add documents to a collection" : "No collections yet"}
                      </div>
                    </div>
                  </Label>
                </RadioGroup>
                {target === "new" ? (
                  <Input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="Collection name" />
                ) : (
                  <Select value={storeChoice} onValueChange={setStoreId}>
                    <SelectTrigger className="w-full">
                      <SelectValue placeholder="Select a collection" />
                    </SelectTrigger>
                    <SelectContent>
                      {stores.data?.map((s) => (
                        <SelectItem key={s.id} value={s.id}>
                          {s.name ?? s.id}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-2">
                  <Label>Vector provider</Label>
                  <Select value={providerChoice} onValueChange={setProviderId} disabled={target === "existing"}>
                    <SelectTrigger className="w-full">
                      <SelectValue placeholder="Select a provider" />
                    </SelectTrigger>
                    <SelectContent>
                      {providers.data?.map((p) => (
                        <SelectItem key={p.provider_id} value={p.provider_id}>
                          {p.provider_id}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div className="space-y-2">
                  <Label>Embedding model</Label>
                  {target === "existing" ? (
                    <Input value={selectedStore?.embedding_model ?? "—"} disabled />
                  ) : (
                    <Select value={embeddingChoice} onValueChange={setEmbeddingModel}>
                      <SelectTrigger className="w-full">
                        <SelectValue placeholder="Select a model" />
                      </SelectTrigger>
                      <SelectContent>
                        {embeddingModels.data?.map((m) => (
                          <SelectItem key={m.id} value={m.id}>
                            {m.id}
                            {m.embedding_dimension ? ` · ${m.embedding_dimension}d` : ""}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  )}
                </div>
              </div>

              <Collapsible className="group/pdf rounded-lg border">
                <CollapsibleTrigger className="flex w-full items-center gap-2 px-3 py-2 text-sm font-medium">
                  <ChevronRightIcon className="size-4 transition-transform group-data-[state=open]/pdf:rotate-90" />
                  PDF conversion options
                </CollapsibleTrigger>
                <CollapsibleContent className="space-y-4 border-t p-3">
                  <div className="flex items-center justify-between">
                    <Label htmlFor="ocr">Use OCR</Label>
                    <Switch id="ocr" checked={doOcr} onCheckedChange={setDoOcr} />
                  </div>
                  <div className="flex items-center justify-between">
                    <Label htmlFor="tables">Detect table structure</Label>
                    <Switch id="tables" checked={doTables} onCheckedChange={setDoTables} />
                  </div>
                  <div className="space-y-2">
                    <Label>PDF backend</Label>
                    <Select
                      value={pdfBackend}
                      onValueChange={(v) => setPdfBackend(v as IngestOptions["pdf_backend"])}
                    >
                      <SelectTrigger className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="pypdfium">PyPDFium</SelectItem>
                        <SelectItem value="docling_parse_v4">Docling Parse v4</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </CollapsibleContent>
              </Collapsible>
            </CardContent>
            <CardFooter className="justify-end">
              <Button onClick={() => start.mutate()} disabled={!canStart}>
                {start.isPending && <Loader2Icon className="animate-spin" />}
                Convert and embed
              </Button>
            </CardFooter>
          </Card>

          <div className="space-y-4">
            <h3 className="text-sm font-medium">Recent jobs</h3>
            {jobs.data?.length === 0 && (
              <p className="text-muted-foreground text-sm">No ingestion jobs yet.</p>
            )}
            {jobs.data?.map((job) => <JobCard key={job.id} initial={job} />)}

            <h3 className="pt-4 text-sm font-medium">Collections</h3>
            {stores.data?.length === 0 && <p className="text-muted-foreground text-sm">No collections yet.</p>}
            <ul className="space-y-2">
              {stores.data?.map((s) => (
                <li key={s.id} className="rounded-lg border p-3 text-sm">
                  <div className="font-medium">{s.name ?? s.id}</div>
                  <div className="text-muted-foreground truncate font-mono text-xs">{s.embedding_model ?? "—"}</div>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  )
}
