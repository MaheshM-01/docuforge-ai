import type { ReactNode } from 'react';
import {
  FileSearch,
  Activity,
  ShieldCheck,
  FileCode2,
  Rocket,
  Sun,
  Moon,
  X,
  AlertCircle,
} from 'lucide-react';
import type { HealthResponse } from '../../types/docuforge';

export type WorkspaceRoute = 'prelaunch' | 'workbench' | 'triage' | 'validator' | 'exports';

interface AppShellProps {
  activeRoute: WorkspaceRoute;
  onSelectRoute: (route: WorkspaceRoute) => void;
  sessionCount: number;
  health: HealthResponse | null;
  backendHealthy: boolean | null;
  isDark: boolean;
  onToggleTheme: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onOpenMenu: () => void;
  onBackToShowcase?: () => void;
  headerActions?: ReactNode;
  children: ReactNode;
}

const NAV_ITEMS: {
  id: WorkspaceRoute;
  label: string;
  sublabel: string;
  icon: typeof FileSearch;
}[] = [
  {
    id: 'prelaunch',
    label: 'Pre-Launch & Pilot',
    sublabel: 'Docs, verticals & book',
    icon: Rocket,
  },
  {
    id: 'workbench',
    label: 'Document Workbench',
    sublabel: 'Canvas, entities & tables',
    icon: FileSearch,
  },
  {
    id: 'triage',
    label: 'Triage & Pipeline',
    sublabel: 'XY-Cut & engine trace',
    icon: Activity,
  },
  {
    id: 'validator',
    label: 'Rule Validator',
    sublabel: 'GSTIN Mod-36 & math',
    icon: ShieldCheck,
  },
  {
    id: 'exports',
    label: 'Export Compiler',
    sublabel: 'Markdown, Tally XML & JSON',
    icon: FileCode2,
  },
];

export function AppShell({
  activeRoute,
  onSelectRoute,
  sessionCount,
  health,
  backendHealthy,
  isDark,
  onToggleTheme,
  mobileOpen,
  onCloseMobile,
  onOpenMenu,
  onBackToShowcase,
  headerActions,
  children,
}: AppShellProps) {
  const activeMeta = NAV_ITEMS.find((i) => i.id === activeRoute) ?? NAV_ITEMS[0];

  const railBody = (
    <div className="flex h-full flex-col bg-white dark:bg-[#0E131E] border-r border-slate-200 dark:border-slate-800/90">
      {/* Brand Lockup */}
      <div className="flex h-14 items-center justify-between px-4 border-b border-slate-200 dark:border-slate-800/90">
        <button
          type="button"
          onClick={() => {
            onSelectRoute('workbench');
            onCloseMobile();
          }}
          className="flex items-center gap-2.5 text-left rounded-md focus-visible:outline-2 focus-visible:outline-blue-700"
        >
          <div className="h-7 w-7 rounded-md bg-blue-700 text-white flex items-center justify-center shrink-0">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <rect x="3" y="3" width="18" height="18" rx="2.5" stroke="currentColor" strokeWidth="2" />
              <path d="M7.5 8.5h9M7.5 12h6M7.5 15.5h7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </div>
          <div>
            <span className="font-display text-base font-bold tracking-tight text-slate-950 dark:text-white block leading-none">
              DocuForge
            </span>
            <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400 tracking-wide">
              {health ? `CORE v${health.version}` : 'DOCUMENT INTEL'}
            </span>
          </div>
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="lg:hidden p-1.5 text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white rounded-md"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Navigation */}
      <nav aria-label="Primary workspaces" className="flex-1 px-2.5 py-4 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeRoute === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectRoute(item.id);
                onCloseMobile();
              }}
              aria-current={isActive ? 'page' : undefined}
              className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-left transition-colors focus-visible:outline-2 focus-visible:outline-blue-700 ${
                isActive
                  ? 'bg-blue-50/90 text-blue-950 dark:bg-blue-950/40 dark:text-white border border-blue-200/70 dark:border-blue-800/60'
                  : 'text-slate-600 hover:bg-stone-100 hover:text-slate-950 dark:text-slate-400 dark:hover:bg-slate-900/70 dark:hover:text-slate-100 border border-transparent'
              }`}
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <Icon
                  className={`h-4 w-4 shrink-0 ${
                    isActive
                      ? 'text-blue-700 dark:text-blue-400'
                      : 'text-slate-400 dark:text-slate-500'
                  }`}
                />
                <div className="min-w-0">
                  <div className="text-[13px] font-semibold leading-tight truncate">
                    {item.label}
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 truncate mt-0.5">
                    {item.sublabel}
                  </div>
                </div>
              </div>
              {item.id === 'workbench' && sessionCount > 0 && (
                <span className="ml-2 px-1.5 py-0.5 text-[11px] font-mono font-semibold tabular-nums rounded bg-stone-100 text-slate-700 dark:bg-slate-900 dark:text-slate-300 border border-slate-200 dark:border-slate-800">
                  {sessionCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom Engine Health & Controls */}
      <div className="p-3 border-t border-slate-200 dark:border-slate-800/90 space-y-2.5">
        <div className="px-2.5 py-2 rounded-lg bg-stone-50 dark:bg-slate-900/80 border border-slate-200/80 dark:border-slate-800 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`h-2 w-2 rounded-full shrink-0 ${
                backendHealthy === true
                  ? 'bg-emerald-600'
                  : backendHealthy === false
                    ? 'bg-red-600'
                    : 'bg-amber-500'
              }`}
            />
            <span className="font-mono text-[11px] text-slate-700 dark:text-slate-300 truncate">
              {backendHealthy === true
                ? `OCR: ${health?.ocr_engine || 'Ready'}`
                : backendHealthy === false
                  ? 'API Offline'
                  : 'Connecting...'}
            </span>
          </div>
          <span className="font-mono text-[10px] text-slate-400">:8000</span>
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          className="w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-stone-100 dark:hover:bg-slate-900 border border-slate-200/70 dark:border-slate-800 transition-colors"
        >
          <span>Appearance</span>
          <span className="inline-flex items-center gap-1.5 font-mono text-[11px]">
            {isDark ? (
              <>
                <Moon className="h-3.5 w-3.5 text-blue-400" />
                Dark
              </>
            ) : (
              <>
                <Sun className="h-3.5 w-3.5 text-amber-600" />
                Paper
              </>
            )}
          </span>
        </button>

        {onBackToShowcase && (
          <button
            type="button"
            onClick={onBackToShowcase}
            className="w-full px-3 py-2 rounded-lg text-xs font-mono text-slate-600 dark:text-slate-400 hover:bg-stone-100 dark:hover:bg-slate-900 border border-transparent hover:border-slate-200 dark:hover:border-slate-800 text-left transition-colors"
          >
            ← Back to Editorial Showcase
          </button>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#FAF9F6] dark:bg-[#0B0F17] text-slate-900 dark:text-slate-100">
      <aside className="hidden lg:block w-64 shrink-0 sticky top-0 h-screen">
        {railBody}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/50 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative w-72 max-w-[85vw] h-full z-10">{railBody}</aside>
        </div>
      )}

      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 h-14 bg-white/95 dark:bg-[#0E131E]/95 backdrop-blur-xs border-b border-slate-200 dark:border-slate-800/90 px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={onOpenMenu}
              aria-label="Open navigation"
              className="lg:hidden h-8 w-8 flex items-center justify-center rounded-md border border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M4 6h16M4 12h16M4 18h16" strokeLinecap="round" />
              </svg>
            </button>
            <div className="flex items-center gap-2 min-w-0">
              <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400 dark:text-slate-500 hidden sm:inline">
                DocuForge /
              </span>
              <h1 className="font-display text-sm sm:text-base font-semibold text-slate-950 dark:text-white truncate">
                {activeMeta.label}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">{headerActions}</div>
        </header>

        {backendHealthy === false && (
          <div className="bg-red-50 dark:bg-red-950/40 border-b border-red-200 dark:border-red-900/60 px-4 sm:px-6 py-2.5 flex items-center gap-2 text-xs text-red-800 dark:text-red-300">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>
              FastAPI backend unreachable on <code className="font-mono">/health</code>. Boot with{' '}
              <code className="font-mono bg-red-100 dark:bg-red-900/50 px-1.5 py-0.5 rounded">
                uvicorn app.main:app --port 8000
              </code>
            </span>
          </div>
        )}

        <main className="flex-1 p-4 sm:p-6 max-w-[1600px] w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
