import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { ThemeProvider } from "next-themes"
import { lazy, Suspense, useEffect } from "react"
import { BrowserRouter, Navigate, Outlet, Route, Routes } from "react-router"

import { AppSidebar } from "@/components/app-sidebar"
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar"
import { Toaster } from "@/components/ui/sonner"
import { TooltipProvider } from "@/components/ui/tooltip"
import { useConfig } from "@/hooks/queries"
import { useSettings } from "@/stores/settings"

const ChatPage = lazy(() => import("@/routes/chat").then((m) => ({ default: m.ChatPage })))
const IngestPage = lazy(() => import("@/routes/ingest").then((m) => ({ default: m.IngestPage })))

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { refetchOnWindowFocus: false, retry: 1 },
  },
})

/** Seed persisted settings with the server defaults on first use. */
function SettingsBootstrap() {
  const config = useConfig()
  const applyDefaults = useSettings((s) => s.applyDefaults)
  useEffect(() => {
    if (config.data) applyDefaults(config.data.defaults)
  }, [config.data, applyDefaults])
  return null
}

function Layout() {
  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset className="min-w-0">
        <Suspense fallback={null}>
          <Outlet />
        </Suspense>
      </SidebarInset>
    </SidebarProvider>
  )
}

export default function App() {
  return (
    <ThemeProvider attribute="class" defaultTheme="system" enableSystem disableTransitionOnChange>
      <QueryClientProvider client={queryClient}>
        <TooltipProvider delayDuration={300}>
          <SettingsBootstrap />
          <BrowserRouter>
            <Routes>
              <Route element={<Layout />}>
                <Route index element={<ChatPage />} />
                <Route path="c/:id" element={<ChatPage />} />
                <Route path="ingest" element={<IngestPage />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Route>
            </Routes>
          </BrowserRouter>
          <Toaster richColors position="top-center" />
        </TooltipProvider>
      </QueryClientProvider>
    </ThemeProvider>
  )
}
