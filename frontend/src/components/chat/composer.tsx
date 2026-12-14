import { ArrowUpIcon, FileTextIcon, ImageIcon, PaperclipIcon, SquareIcon, XIcon } from "lucide-react"
import { useRef, useState, type DragEvent, type KeyboardEvent } from "react"
import { toast } from "sonner"

import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"

const ext = (name: string) => name.split(".").pop()?.toLowerCase() ?? ""

export function Composer({
  onSend,
  onStop,
  busy,
  disabled,
  disabledReason,
  imageFormats,
  documentFormats,
}: {
  onSend: (text: string, files: File[]) => void
  onStop: () => void
  busy: boolean
  disabled?: boolean
  disabledReason?: string
  imageFormats: string[]
  documentFormats: string[]
}) {
  const [text, setText] = useState("")
  const [files, setFiles] = useState<File[]>([])
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const accepted = [...imageFormats, ...documentFormats]

  const addFiles = (list: FileList | File[]) => {
    const incoming = Array.from(list)
    const rejected = incoming.filter((f) => !accepted.includes(ext(f.name)))
    if (rejected.length) {
      toast.error(`Unsupported file type: ${rejected.map((f) => f.name).join(", ")}`)
    }
    setFiles((prev) => [...prev, ...incoming.filter((f) => accepted.includes(ext(f.name)))])
  }

  const canSend = !busy && !disabled && (text.trim().length > 0 || files.length > 0)

  const submit = () => {
    if (!canSend) return
    onSend(text.trim(), files)
    setText("")
    setFiles([])
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit()
    }
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files)
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      className={cn(
        "bg-background focus-within:ring-ring/50 rounded-2xl border shadow-sm transition focus-within:ring-[3px]",
        dragging && "border-primary ring-primary/30 ring-[3px]",
      )}
    >
      {files.length > 0 && (
        <div className="flex flex-wrap gap-2 px-3 pt-3">
          {files.map((f, i) => (
            <span
              key={`${f.name}-${i}`}
              className="bg-muted inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs"
            >
              {imageFormats.includes(ext(f.name)) ? (
                <ImageIcon className="size-3.5" />
              ) : (
                <FileTextIcon className="size-3.5" />
              )}
              <span className="max-w-48 truncate">{f.name}</span>
              <button
                type="button"
                aria-label={`Remove ${f.name}`}
                className="text-muted-foreground hover:text-foreground"
                onClick={() => setFiles((prev) => prev.filter((_, j) => j !== i))}
              >
                <XIcon className="size-3" />
              </button>
            </span>
          ))}
        </div>
      )}
      <Textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder={disabled && disabledReason ? disabledReason : "Send a message…"}
        disabled={disabled}
        rows={1}
        className="max-h-60 min-h-12 resize-none border-0 bg-transparent px-4 py-3 shadow-none focus-visible:ring-0 dark:bg-transparent"
      />
      <div className="flex items-center justify-between px-2 pb-2">
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept={accepted.map((f) => `.${f}`).join(",")}
          onChange={(e) => {
            if (e.target.files) addFiles(e.target.files)
            e.target.value = ""
          }}
        />
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              onClick={() => inputRef.current?.click()}
              disabled={disabled || busy}
              aria-label="Attach files"
            >
              <PaperclipIcon />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Attach images or documents ({accepted.join(", ")})</TooltipContent>
        </Tooltip>
        {busy ? (
          <Button size="icon" variant="secondary" onClick={onStop} aria-label="Stop">
            <SquareIcon className="fill-current" />
          </Button>
        ) : (
          <Button size="icon" onClick={submit} disabled={!canSend} aria-label="Send">
            <ArrowUpIcon />
          </Button>
        )}
      </div>
    </div>
  )
}
