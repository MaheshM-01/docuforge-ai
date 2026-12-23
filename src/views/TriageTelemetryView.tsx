import { Activity, CheckCircle2, Layers } from 'lucide-react';
import type { HealthResponse, ProcessedDocumentSession } from '../types/docuforge';
import { StatusBadge } from '../components/ui/StatusBadge';

interface TriageTelemetryViewProps {
  sessions: ProcessedDocumentSession[];
  activeDocId: string | null;
  onSelectDoc: (id: string) => void;
  health: HealthResponse | null;
}

export function TriageTelemetryView({
  sessions,
  activeDocId,
  onSelectDoc,
  health,
}: TriageTelemetryViewProps) {
  const active = sessions.find((s) => s.id === activeDocId) ?? sessions[0] ?? null;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
          Document Triage &amp; Pipeline Execution Trace
        </h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Inspect live backend triage decisions (digital vector vs scanned OCR), XY-Cut stages, and confidence distribution from <code className="font-mono">app/core/pipeline.py</code>.
        </p>
      </div>

      {/* System Runtime Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl divide-y lg:divide-y-0 lg:divide-x divide-slate-200 dark:divide-slate-800">
        <div className="p-4">
          <p className="text-[11px] font-mono uppercase text-slate-500">API Engine</p>
          <p className="mt-1 font-mono text-lg font-semibold text-slate-950 dark:text-white">
            {health?.app_name ?? 'DocuForge AI'}
          </p>
          <p className="text-xs text-slate-500">v{health?.version ?? '1.0.0'}</p>
        </div>
        <div className="p-4">
          <p className="text-[11px] font-mono uppercase text-slate-500">OCR Adapter</p>
          <p className="mt-1 font-mono text-lg font-semibold text-blue-700 dark:text-blue-400">
            {health?.ocr_engine ?? '—'}
          </p>
          <p className="text-xs text-slate-500">Environment: {health?.environment ?? '—'}</p>
        </div>
        <div className="p-4">
          <p className="text-[11px] font-mono uppercase text-slate-500">Session Docs</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-slate-950 dark:text-white">
            {sessions.length}
          </p>
          <p className="text-xs text-slate-500">In active inspection session</p>
        </div>
        <div className="p-4">
          <p className="text-[11px] font-mono uppercase text-slate-500">Active Latency</p>
          <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-emerald-700 dark:text-emerald-400">
            {active ? `${(active.pipeline.processing_time_ms / 1000).toFixed(2)}s` : '—'}
          </p>
          <p className="text-xs text-slate-500">Total pipeline execution</p>
        </div>
      </div>

      {!active ? (
        <div className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-xs text-slate-500">
          Process a document in the Workbench to inspect real triage signals and stage traces.
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
          {/* Triage Attributes */}
          <section className="xl:col-span-6 bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white flex items-center gap-2">
                <Activity className="h-4 w-4 text-blue-700 dark:text-blue-400" />
                <span>Triage Diagnostics · {active.pipeline.filename}</span>
              </h3>
              <StatusBadge status={active.pipeline.triage.doc_type} compact />
            </div>

            <div className="divide-y divide-slate-200 dark:divide-slate-800 text-xs">
              {[
                { label: 'Page Count', val: String(active.pipeline.triage.page_count) },
                {
                  label: 'Native Text Layer',
                  val: active.pipeline.triage.has_text_layer ? 'Detected' : 'Absent',
                },
                {
                  label: 'Raster Images Present',
                  val: active.pipeline.triage.has_raster_images ? 'Yes' : 'No',
                },
                {
                  label: 'Vector Grid Lines',
                  val: active.pipeline.triage.has_vector_lines ? 'Yes' : 'No',
                },
                {
                  label: 'OCR Path Required',
                  val: active.pipeline.triage.needs_ocr ? 'Yes (OpenCV + OCR)' : 'No (Direct Vector)',
                },
                {
                  label: 'Character Density',
                  val: active.pipeline.triage.character_density.toFixed(4),
                },
                {
                  label: 'Quality Score',
                  val: `${(active.pipeline.quality_score * 100).toFixed(1)}%`,
                },
              ].map((row) => (
                <div key={row.label} className="px-5 py-3 flex items-center justify-between">
                  <span className="text-slate-600 dark:text-slate-400">{row.label}</span>
                  <span className="font-mono font-semibold text-slate-950 dark:text-white">
                    {row.val}
                  </span>
                </div>
              ))}
            </div>
          </section>

          {/* Execution Steps & Confidence Buckets */}
          <section className="xl:col-span-6 bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800">
              <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white flex items-center gap-2">
                <Layers className="h-4 w-4 text-blue-700 dark:text-blue-400" />
                <span>Pipeline Stages &amp; Confidence Buckets</span>
              </h3>
            </div>

            <div className="p-5 space-y-5">
              <div className="space-y-2">
                <p className="font-mono text-[11px] uppercase text-slate-500">Executed Steps</p>
                <div className="flex flex-wrap gap-1.5">
                  {active.pipeline.pipeline_steps.map((step, i) => (
                    <span
                      key={i}
                      className="px-2.5 py-1 rounded-md bg-stone-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 font-mono text-[11px] inline-flex items-center gap-1"
                    >
                      <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                      {step}
                    </span>
                  ))}
                </div>
              </div>

              <div className="space-y-2.5 pt-2 border-t border-slate-200 dark:border-slate-800">
                <p className="font-mono text-[11px] uppercase text-slate-500">
                  OCR Line Confidence Distribution
                </p>
                {Object.entries(active.pipeline.confidence_distribution).map(([bucket, count]) => (
                  <div key={bucket} className="flex items-center justify-between text-xs font-mono">
                    <span className="text-slate-600 dark:text-slate-400">{bucket}</span>
                    <span className="font-semibold text-slate-950 dark:text-white">{count} lines</span>
                  </div>
                ))}
              </div>

              {sessions.length > 1 && (
                <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-2">
                  <p className="font-mono text-[11px] uppercase text-slate-500">Switch Document</p>
                  <div className="flex flex-wrap gap-1.5">
                    {sessions.map((s) => (
                      <button
                        key={s.id}
                        type="button"
                        onClick={() => onSelectDoc(s.id)}
                        className={`px-2.5 py-1 rounded text-xs font-mono border ${
                          s.id === active.id
                            ? 'bg-blue-700 text-white border-blue-700'
                            : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-800'
                        }`}
                      >
                        {s.pipeline.filename}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
