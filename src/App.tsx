import { useCallback, useEffect, useState } from 'react';
import { Upload } from 'lucide-react';
import type { HealthResponse, ProcessedDocumentSession } from './types/docuforge';
import { getHealth } from './api/docuforgeClient';
import { AppShell, type WorkspaceRoute } from './components/ui/AppShell';
import { UploadIngestModal } from './components/UploadIngestModal';
import { LandingShowcaseView } from './views/LandingShowcaseView';
import { WorkbenchView } from './views/WorkbenchView';
import { TriageTelemetryView } from './views/TriageTelemetryView';
import { ValidatorView } from './views/ValidatorView';
import { ExportCompilerView } from './views/ExportCompilerView';
import { PreLaunchView } from './views/PreLaunchView';

export function App() {
  const [viewSurface, setViewSurface] = useState<'showcase' | 'console'>('showcase');
  const [activeRoute, setActiveRoute] = useState<WorkspaceRoute>('workbench');
  const [isDark, setIsDark] = useState<boolean>(false);
  const [mobileOpen, setMobileOpen] = useState<boolean>(false);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [sessions, setSessions] = useState<ProcessedDocumentSession[]>([]);
  const [activeDocId, setActiveDocId] = useState<string | null>(null);

  useEffect(() => {
    const root = window.document.documentElement;
    if (viewSurface === 'console' && isDark) root.classList.add('dark');
    else root.classList.remove('dark');
  }, [isDark, viewSurface]);

  useEffect(() => {
    getHealth()
      .then((h) => {
        setHealth(h);
        setBackendHealthy(h.status === 'healthy');
      })
      .catch(() => setBackendHealthy(false));
  }, []);

  const handleCachePagePreview = useCallback(
    (docId: string, pageNum: number, url: string) => {
      setSessions((prev) =>
        prev.map((s) =>
          s.id === docId
            ? { ...s, pagePreviewUrls: { ...s.pagePreviewUrls, [pageNum]: url } }
            : s
        )
      );
    },
    []
  );

  const activeSession =
    sessions.find((s) => s.id === activeDocId) ?? sessions[0] ?? null;

  return (
    <>
      {viewSurface === 'showcase' ? (
        <LandingShowcaseView
          health={health}
          backendHealthy={backendHealthy}
          onEnterConsole={() => {
            setViewSurface('console');
            setActiveRoute('workbench');
          }}
          onQuickUpload={() => {
            setViewSurface('console');
            setActiveRoute('workbench');
            setUploadOpen(true);
          }}
        />
      ) : (
        <AppShell
          activeRoute={activeRoute}
          onSelectRoute={setActiveRoute}
          sessionCount={sessions.length}
          health={health}
          backendHealthy={backendHealthy}
          isDark={isDark}
          onToggleTheme={() => setIsDark((d) => !d)}
          mobileOpen={mobileOpen}
          onCloseMobile={() => setMobileOpen(false)}
          onOpenMenu={() => setMobileOpen(true)}
          onBackToShowcase={() => setViewSurface('showcase')}
          headerActions={
            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              className="h-8 px-3 rounded-md bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Process Document</span>
            </button>
          }
        >
          {activeRoute === 'prelaunch' && (
            <PreLaunchView
              onOpenWorkbench={() => setActiveRoute('workbench')}
              onOpenUpload={() => setUploadOpen(true)}
            />
          )}

          {activeRoute === 'workbench' && (
            <WorkbenchView
              sessions={sessions}
              activeDocId={activeDocId}
              onSelectDoc={setActiveDocId}
              onOpenUpload={() => setUploadOpen(true)}
              onCachePagePreview={handleCachePagePreview}
            />
          )}

          {activeRoute === 'triage' && (
            <TriageTelemetryView
              sessions={sessions}
              activeDocId={activeDocId}
              onSelectDoc={setActiveDocId}
              health={health}
            />
          )}

          {activeRoute === 'validator' && (
            <ValidatorView activeSession={activeSession} />
          )}

          {activeRoute === 'exports' && (
            <ExportCompilerView activeSession={activeSession} />
          )}
        </AppShell>
      )}

      <UploadIngestModal
        isOpen={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onProcessed={(doc) => {
          setSessions((prev) => [doc, ...prev]);
          setActiveDocId(doc.id);
          setViewSurface('console');
          setActiveRoute('workbench');
        }}
      />
    </>
  );
}

export default App;
