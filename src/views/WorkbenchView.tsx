import { useEffect, useState } from 'react';
import {
  FileText,
  KeyRound,
  Table2,
  AlignLeft,
  Upload,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';
import type { ProcessedDocumentSession } from '../types/docuforge';
import { renderPagePreviewUrl } from '../api/docuforgeClient';
import { OpticalCanvas, type OverlayLayer } from '../components/OpticalCanvas';

interface WorkbenchViewProps {
  sessions: ProcessedDocumentSession[];
  activeDocId: string | null;
  onSelectDoc: (id: string) => void;
  onOpenUpload: () => void;
  onCachePagePreview: (docId: string, pageNum: number, url: string) => void;
}

type InspectorTab = 'entities' | 'keyvalues' | 'tables' | 'lines';

export function WorkbenchView({
  sessions,
  activeDocId,
  onSelectDoc,
  onOpenUpload,
  onCachePagePreview,
}: WorkbenchViewProps) {
  const activeSession = sessions.find((s) => s.id === activeDocId) ?? sessions[0] ?? null;

  const [currentPageNum, setCurrentPageNum] = useState<number>(1);
  const [activeOverlay, setActiveOverlay] = useState<OverlayLayer>('entities');
  const [activeTab, setActiveTab] = useState<InspectorTab>('entities');
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [loadingPreview, setLoadingPreview] = useState<boolean>(false);

  useEffect(() => {
    setCurrentPageNum(1);
    setSelectedIndex(null);
  }, [activeSession?.id]);

  // Lazy-render additional PDF pages on demand
  useEffect(() => {
    if (!activeSession) return;
    if (activeSession.pagePreviewUrls[currentPageNum]) return;
    let cancelled = false;
    setLoadingPreview(true);
    renderPagePreviewUrl(activeSession.file, currentPageNum)
      .then((url) => {
        if (!cancelled) onCachePagePreview(activeSession.id, currentPageNum, url);
      })
      .catch(() => {
        // handled cleanly by OpticalCanvas placeholder
      })
      .finally(() => {
        if (!cancelled) setLoadingPreview(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeSession, currentPageNum, onCachePagePreview]);

  if (!activeSession) {
    return (
      <div className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl p-12 text-center space-y-4">
        <FileText className="h-9 w-9 text-slate-400 mx-auto" />
        <div>
          <h2 className="font-display text-lg font-bold text-slate-950 dark:text-white">
            DocuForge Multimodal Workbench
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1 max-w-lg mx-auto">
            Upload any PDF, GST invoice, purchase order, or scanned image to inspect real 2D layout bounding boxes, XY-Cut reading order, key-value raycasting, and reconstructed Markdown tables.
          </p>
        </div>
        <button
          type="button"
          onClick={onOpenUpload}
          className="h-10 px-5 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold inline-flex items-center gap-2"
        >
          <Upload className="h-4 w-4" />
          <span>Upload First Document</span>
        </button>
      </div>
    );
  }

  const p = activeSession.pipeline;
  const currentPageObj = p.pages.find((pg) => pg.page_number === currentPageNum) ?? p.pages[0];
  const pageEntities = p.entities.filter((e) => e.page === currentPageNum);
  const pageKvs = p.key_values.filter((kv) => kv.page === currentPageNum);
  const pageLines = currentPageObj?.lines ?? [];

  const handleSelectOverlay = (layer: OverlayLayer) => {
    setActiveOverlay(layer);
    setSelectedIndex(null);
    if (layer === 'entities') setActiveTab('entities');
    else if (layer === 'keyvalues') setActiveTab('keyvalues');
    else setActiveTab('lines');
  };

  return (
    <div className="space-y-4">
      {/* Document Bar */}
      <div className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3 min-w-0">
          <select
            value={activeSession.id}
            onChange={(e) => onSelectDoc(e.target.value)}
            aria-label="Select processed document"
            className="h-8 px-2.5 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono text-xs text-slate-900 dark:text-white max-w-xs"
          >
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.pipeline.filename} ({s.pipeline.page_count}p · {s.pipeline.doc_type})
              </option>
            ))}
          </select>

          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
            <span>Q {(p.quality_score * 100).toFixed(0)}%</span>
            <span>·</span>
            <span>{(p.processing_time_ms / 1000).toFixed(2)}s</span>
            <span>·</span>
            <span>{p.entities.length} entities</span>
            <span>·</span>
            <span>{p.tables.length} tables</span>
          </div>
        </div>

        <button
          type="button"
          onClick={onOpenUpload}
          className="h-8 px-3 rounded-md bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold inline-flex items-center gap-1.5"
        >
          <Upload className="h-3.5 w-3.5" />
          <span>Process Document</span>
        </button>
      </div>

      {/* Split Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-stretch min-h-[660px]">
        <div className="xl:col-span-7 flex flex-col min-h-[560px]">
          <OpticalCanvas
            page={currentPageObj}
            previewUrl={activeSession.pagePreviewUrls[currentPageNum] ?? null}
            totalPages={p.page_count}
            currentPageNum={currentPageNum}
            onSelectPage={(pg) => {
              setCurrentPageNum(pg);
              setSelectedIndex(null);
            }}
            entities={p.entities}
            keyValues={p.key_values}
            activeOverlay={activeOverlay}
            onSelectOverlay={handleSelectOverlay}
            selectedIndex={selectedIndex}
            onSelectItem={setSelectedIndex}
            loadingPreview={loadingPreview}
          />
        </div>

        <section className="xl:col-span-5 flex flex-col bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
          <div className="px-4 py-2.5 border-b border-slate-200 dark:border-slate-800 bg-stone-50/70 dark:bg-slate-900/50 flex flex-wrap gap-1">
            {(
              [
                { id: 'entities', label: `Entities (${pageEntities.length})`, icon: FileText },
                { id: 'keyvalues', label: `Key-Values (${pageKvs.length})`, icon: KeyRound },
                { id: 'tables', label: `Tables (${p.tables.length})`, icon: Table2 },
                { id: 'lines', label: `XY Order (${pageLines.length})`, icon: AlignLeft },
              ] as const
            ).map((t) => {
              const Icon = t.icon;
              const isAct = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(t.id);
                    if (t.id !== 'tables') setActiveOverlay(t.id);
                  }}
                  className={`px-2.5 py-1.5 rounded-md text-xs font-medium inline-flex items-center gap-1.5 ${
                    isAct
                      ? 'bg-white dark:bg-slate-800 text-slate-950 dark:text-white shadow-2xs border border-slate-200/80 dark:border-slate-700'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{t.label}</span>
                </button>
              );
            })}
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-2.5 thin-scroll">
            {activeTab === 'entities' &&
              (pageEntities.length === 0 ? (
                <p className="text-xs text-slate-500 text-center py-8">
                  No structured entities detected on page {currentPageNum}.
                </p>
              ) : (
                pageEntities.map((ent, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setActiveOverlay('entities');
                      setSelectedIndex(idx);
                    }}
                    className={`w-full text-left p-3 rounded-lg border transition-colors ${
                      selectedIndex === idx && activeOverlay === 'entities'
                        ? 'border-blue-600 bg-blue-50/70 dark:bg-blue-950/30'
                        : 'border-slate-200 dark:border-slate-800 hover:bg-stone-50 dark:hover:bg-slate-900/40'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-slate-500">
                        {ent.entity_type}
                      </span>
                      <div className="flex items-center gap-1.5 font-mono text-[11px]">
                        {ent.validation_status === 'warning' ? (
                          <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-400">
                            <AlertTriangle className="h-3 w-3" /> Checksum
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
                            <CheckCircle2 className="h-3 w-3" /> {(ent.confidence * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    </div>
                    <p className="mt-1 font-mono text-xs font-semibold text-slate-950 dark:text-white break-words">
                      {ent.normalized}
                    </p>
                    {ent.validation_error && (
                      <p className="mt-1 text-[11px] text-amber-700 dark:text-amber-400">
                        {ent.validation_error}
                      </p>
                    )}
                  </button>
                ))
              ))}

            {activeTab === 'keyvalues' &&
              (pageKvs.length === 0 ? (
                <p className="text-xs text-slate-500 text-center py-8">
                  No 2D raycasted key-value pairs on page {currentPageNum}.
                </p>
              ) : (
                pageKvs.map((kv, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setActiveOverlay('keyvalues');
                      setSelectedIndex(idx);
                    }}
                    className={`w-full text-left p-3 rounded-lg border transition-colors ${
                      selectedIndex === idx && activeOverlay === 'keyvalues'
                        ? 'border-blue-600 bg-blue-50/70 dark:bg-blue-950/30'
                        : 'border-slate-200 dark:border-slate-800 hover:bg-stone-50 dark:hover:bg-slate-900/40'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
                      <span className="uppercase">{kv.label_text}</span>
                      <span>
                        {kv.geometric_relation} · {(kv.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="mt-1 font-mono text-xs font-semibold text-slate-950 dark:text-white break-words">
                      {kv.value_text}
                    </p>
                  </button>
                ))
              ))}

            {activeTab === 'tables' &&
              (p.tables.length === 0 ? (
                <p className="text-xs text-slate-500 text-center py-8">
                  No tables extracted across document.
                </p>
              ) : (
                p.tables.map((tbl, idx) => (
                  <div
                    key={idx}
                    className="border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden"
                  >
                    <div className="px-3 py-2 bg-stone-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800 font-mono text-[11px] flex justify-between">
                      <span>
                        Table #{tbl.table_index + 1} · Pg {tbl.page}
                      </span>
                      <span>
                        {tbl.rows}x{tbl.cols} ({tbl.extraction_method})
                      </span>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-[11px] font-mono border-collapse">
                        {tbl.headers.length > 0 && (
                          <thead>
                            <tr className="bg-stone-100/70 dark:bg-slate-900/60 border-b border-slate-200 dark:border-slate-800">
                              {tbl.headers.map((h, hi) => (
                                <th key={hi} className="p-2 font-semibold">
                                  {h}
                                </th>
                              ))}
                            </tr>
                          </thead>
                        )}
                        <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                          {tbl.data.map((row, ri) => (
                            <tr key={ri}>
                              {row.map((cell, ci) => (
                                <td key={ci} className="p-2">
                                  {cell}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ))
              ))}

            {activeTab === 'lines' &&
              pageLines.map((line, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => {
                    setActiveOverlay('lines');
                    setSelectedIndex(idx);
                  }}
                  className={`w-full text-left p-2.5 rounded-lg border transition-colors text-xs ${
                    selectedIndex === idx && activeOverlay === 'lines'
                      ? 'border-blue-600 bg-blue-50/70 dark:bg-blue-950/30'
                      : 'border-slate-200 dark:border-slate-800 hover:bg-stone-50 dark:hover:bg-slate-900/40'
                  }`}
                >
                  <div className="flex items-center justify-between font-mono text-[10px] text-slate-400">
                    <span>
                      #{line.reading_order_idx} · {line.origin}
                    </span>
                    <span>{(line.confidence * 100).toFixed(0)}%</span>
                  </div>
                  <p className="mt-1 font-mono text-slate-900 dark:text-slate-100 break-words">
                    {line.text}
                  </p>
                </button>
              ))}
          </div>
        </section>
      </div>
    </div>
  );
}
