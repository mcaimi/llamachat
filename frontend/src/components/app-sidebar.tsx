import { useMutation, useQueryClient } from "@tanstack/react-query"
import {
  DatabaseIcon,
  FileDownIcon,
  FileJsonIcon,
  MessageSquarePlusIcon,
  MonitorIcon,
  MoonIcon,
  MoreHorizontalIcon,
  PencilIcon,
  SunIcon,
  Trash2Icon,
  UploadIcon,
  UserIcon,
} from "lucide-react"
import { useTheme } from "next-themes"
import { useRef, useState } from "react"
import { Link, useLocation, useNavigate, useParams } from "react-router"
import { toast } from "sonner"

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupAction,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarMenuSkeleton,
  SidebarRail,
} from "@/components/ui/sidebar"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { keys, useConversations, useHealth, useMe } from "@/hooks/queries"
import { api, type ConversationSummary } from "@/lib/api"
import { cn } from "@/lib/utils"
import { useTurns } from "@/stores/turns"

function ThemeToggle() {
  const { theme, setTheme } = useTheme()
  const next = theme === "light" ? "dark" : theme === "dark" ? "system" : "light"
  const Icon = theme === "light" ? SunIcon : theme === "dark" ? MoonIcon : MonitorIcon
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon" onClick={() => setTheme(next)} aria-label="Toggle theme">
          <Icon />
        </Button>
      </TooltipTrigger>
      <TooltipContent>Theme: {theme ?? "system"}</TooltipContent>
    </Tooltip>
  )
}

function ConversationItem({
  conv,
  active,
  onRename,
  onDelete,
}: {
  conv: ConversationSummary
  active: boolean
  onRename: () => void
  onDelete: () => void
}) {
  const busy = useTurns((s) => !!s.turns[conv.id])
  return (
    <SidebarMenuItem>
      <SidebarMenuButton asChild isActive={active} tooltip={conv.title}>
        <Link to={`/c/${conv.id}`}>
          <span className="truncate">{conv.title}</span>
          {busy && <span className="bg-primary ml-auto size-1.5 shrink-0 animate-pulse rounded-full" />}
        </Link>
      </SidebarMenuButton>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <SidebarMenuAction showOnHover aria-label="Conversation actions">
            <MoreHorizontalIcon />
          </SidebarMenuAction>
        </DropdownMenuTrigger>
        <DropdownMenuContent side="right" align="start">
          <DropdownMenuItem onSelect={onRename}>
            <PencilIcon /> Rename
          </DropdownMenuItem>
          <DropdownMenuItem asChild>
            <a href={api.exportUrl(conv.id, "md")} download>
              <FileDownIcon /> Export Markdown
            </a>
          </DropdownMenuItem>
          <DropdownMenuItem asChild>
            <a href={api.exportUrl(conv.id, "json")} download>
              <FileJsonIcon /> Export JSON
            </a>
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive" onSelect={onDelete} disabled={busy}>
            <Trash2Icon /> Delete
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </SidebarMenuItem>
  )
}

export function AppSidebar() {
  const { id: activeId } = useParams()
  const location = useLocation()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const conversations = useConversations()
  const me = useMe()
  const health = useHealth()
  const importRef = useRef<HTMLInputElement>(null)
  const [renaming, setRenaming] = useState<ConversationSummary | null>(null)
  const [title, setTitle] = useState("")
  const [deleting, setDeleting] = useState<ConversationSummary | null>(null)

  const refreshList = () => queryClient.invalidateQueries({ queryKey: keys.conversations, exact: true })

  const rename = useMutation({
    mutationFn: ({ id, title }: { id: string; title: string }) => api.renameConversation(id, title),
    onSuccess: (conv) => {
      queryClient.setQueryData(keys.conversation(conv.id), conv)
      refreshList()
      setRenaming(null)
    },
    onError: (e) => toast.error(e.message),
  })

  const remove = useMutation({
    mutationFn: (id: string) => api.deleteConversation(id),
    onSuccess: (_, id) => {
      queryClient.removeQueries({ queryKey: keys.conversation(id) })
      refreshList()
      if (id === activeId) navigate("/")
      setDeleting(null)
    },
    onError: (e) => toast.error(e.message),
  })

  const importChat = useMutation({
    mutationFn: (file: File) => api.importConversation(file),
    onSuccess: (conv) => {
      refreshList()
      navigate(`/c/${conv.id}`)
      toast.success(`Imported “${conv.title}”`)
    },
    onError: (e) => toast.error(`Import failed: ${e.message}`),
  })

  return (
    <Sidebar collapsible="icon">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton size="lg" asChild>
              <Link to="/">
                <img src="/logo.png" alt="" className="size-8 shrink-0 object-contain" />
                <div className="grid flex-1 text-left leading-tight">
                  <span className="truncate font-semibold">LlamaChat</span>
                  <span className="text-muted-foreground truncate text-xs">Open source AI assistant</span>
                </div>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton asChild isActive={location.pathname === "/"} tooltip="New chat">
                <Link to="/">
                  <MessageSquarePlusIcon /> <span>New chat</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
            <SidebarMenuItem>
              <SidebarMenuButton
                asChild
                isActive={location.pathname.startsWith("/ingest")}
                tooltip="Document collections"
              >
                <Link to="/ingest">
                  <DatabaseIcon /> <span>Document collections</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarGroup>

        <SidebarGroup className="group-data-[collapsible=icon]:hidden">
          <SidebarGroupLabel>Conversations</SidebarGroupLabel>
          <SidebarGroupAction title="Import conversation" onClick={() => importRef.current?.click()}>
            <UploadIcon /> <span className="sr-only">Import conversation</span>
          </SidebarGroupAction>
          <input
            ref={importRef}
            type="file"
            accept=".json,application/json"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) importChat.mutate(file)
              e.target.value = ""
            }}
          />
          <SidebarGroupContent>
            <SidebarMenu>
              {conversations.isLoading &&
                Array.from({ length: 4 }).map((_, i) => (
                  <SidebarMenuItem key={i}>
                    <SidebarMenuSkeleton />
                  </SidebarMenuItem>
                ))}
              {conversations.data?.length === 0 && (
                <p className="text-muted-foreground px-2 py-1 text-xs">No conversations yet.</p>
              )}
              {conversations.data?.map((conv) => (
                <ConversationItem
                  key={conv.id}
                  conv={conv}
                  active={conv.id === activeId}
                  onRename={() => {
                    setTitle(conv.title)
                    setRenaming(conv)
                  }}
                  onDelete={() => setDeleting(conv)}
                />
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <div className="flex items-center gap-2 px-1 group-data-[collapsible=icon]:flex-col">
          <Tooltip>
            <TooltipTrigger asChild>
              <div className="flex min-w-0 flex-1 items-center gap-2 text-sm group-data-[collapsible=icon]:hidden">
                <UserIcon className="text-muted-foreground size-4 shrink-0" />
                <span className="truncate">{me.data?.id ?? "…"}</span>
              </div>
            </TooltipTrigger>
            <TooltipContent>Signed in as {me.data?.id}</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <span
                className={cn(
                  "size-2 shrink-0 rounded-full",
                  health.data?.backend_reachable
                    ? "bg-emerald-500"
                    : health.isLoading
                      ? "bg-muted-foreground"
                      : "bg-destructive",
                )}
              />
            </TooltipTrigger>
            <TooltipContent>
              {health.data?.backend_reachable ? "AI backend reachable" : "AI backend unreachable"}
            </TooltipContent>
          </Tooltip>
          <ThemeToggle />
        </div>
      </SidebarFooter>
      <SidebarRail />

      <Dialog open={!!renaming} onOpenChange={(open) => !open && setRenaming(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Rename conversation</DialogTitle>
          </DialogHeader>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              if (renaming && title.trim()) rename.mutate({ id: renaming.id, title: title.trim() })
            }}
            className="space-y-4"
          >
            <Input value={title} onChange={(e) => setTitle(e.target.value)} autoFocus maxLength={200} />
            <DialogFooter>
              <Button type="button" variant="ghost" onClick={() => setRenaming(null)}>
                Cancel
              </Button>
              <Button type="submit" disabled={!title.trim() || rename.isPending}>
                Save
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <AlertDialog open={!!deleting} onOpenChange={(open) => !open && setDeleting(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete conversation?</AlertDialogTitle>
            <AlertDialogDescription>
              “{deleting?.title}” will be permanently deleted.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => deleting && remove.mutate(deleting.id)}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Sidebar>
  )
}
