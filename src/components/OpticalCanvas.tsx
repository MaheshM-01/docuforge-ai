import { useState } from 'react';
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Eye,
  EyeOff,
  ChevronLeft,
  ChevronRight,
  ImageOff,
} from 'lucide-react';
import type {
  BoundingBox,
  ExtractedEntity,
  KeyValueAssociation,
  OCRLine,
  PageResult,
} from '../types/docuforge';

export type OverlayLayer = 'entities' | 'keyvalues' | 'lines';
export type OpticalFilter = 'original' | 'enhanced' | 'binarized';

interface OpticalCanvasProps {
  page: PageResult | undefined;
  previewUrl: string | null;
  totalPages: number;
  currentPageNum: number;
  onSelectPage: (pageNum: number) => void;
  entities: ExtractedEntity[];
  keyValues: KeyValueAssociation[];
  activeOverlay: OverlayLayer;
  onSelectOverlay: (layer: OverlayLayer) => void;
  selectedIndex: number | null;
  onSelectItem: (index: number) => void;
  loadingPreview?: boolean;
}

export function OpticalCanvas({
  page,
  previewUrl,
  totalPages,
  currentPageNum,
  onSelectPage,
  entities,
  keyValues,
  activeOverlay,
  onSelectOverlay,
  selectedIndex,
  onSelectItem,
  loadingPreview = false,
}: OpticalCanvasProps) {
  const [filterMode, setFilterMode] = useState<OpticalFilter>('original');
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [zoom, setZoom] = useState<number>(100);

  const pageWidth = page?.width && page.width > 0 ? page.width : 1000;
  const pageHeight = page?.height && page.height > 0 ? page.height : 1414;

  const filterCss = (): string => {
    if (filterMode === 'enhanced') return 'contrast(1.14) brightness(1.03) saturate(0.9)';
    if (filterMode === 'binarized') return 'grayscale(1) contrast(1.48) brightness(1.06)';
    return 'none';
  };

  const toStyle = (bbox: BoundingBox) => {
    const top = `${(bbox.y1 / pageHeight) * 100}%`;
    const left = `${(bbox.x1 / pageWidth) * 100}%`;
    const width = `${Math.max(0.5, (bbox.width / pageWidth) * 100)}%`;
    const height = `${Math.max(0.5, (bbox.height / pageHeight) * 100)}%`;
    return { top, left, width, height };
  };

  const pageEntities = entities.filter((e) => e.page === currentPageNum);
  const pageKvs = keyValues.filter((kv) => kv.page === currentPageNum);
  const pageLines: OCRLine[] = page?.lines ?? [];

  return (
    <section
      aria-label="Document optical preview and bounding box canvas"
      className="flex flex-col h-full bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden"
    >
      {/* Toolbar */}
      <div className="px-3.5 py-2.5 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-stone-50/70 dark:bg-slate-900/50">
        {/* Overlay Layer Selector */}
        <div className="flex items-center gap-1 p-0.5 rounded-lg bg-stone-200/70 dark:bg-slate-800/80">
          {(
            [
              { id: 'entities', label: `Entities (${pageEntities.length})` },
              { id: 'keyvalues', label: `K-V (${pageKvs.length})` },
              { id: 'lines', label: `XY Lines (${pageLines.length})` },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectOverlay(item.id)}
              className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors ${
                activeOverlay === item.id
                  ? 'bg-white dark:bg-slate-950 text-slate-950 dark:text-white shadow-2xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        {/* Page Navigation, Filters & Zoom */}
        <div className="flex flex-wrap items-center gap-2">
          {totalPages > 1 && (
            <div className="flex items-center border border-slate-200 dark:border-slate-700 rounded-md bg-white dark:bg-slate-900">
              <button
                type="button"
                disabled={currentPageNum <= 1}
                onClick={() => onSelectPage(currentPageNum - 1)}
                aria-label="Previous page"
                className="p-1.5 text-slate-600 dark:text-slate-300 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="px-2 font-mono text-[11px] tabular-nums">
                {currentPageNum} / {totalPages}
              </span>
              <button
                type="button"
                disabled={currentPageNum >= totalPages}
                onClick={() => onSelectPage(currentPageNum + 1)}
                aria-label="Next page"
                className="p-1.5 text-slate-600 dark:text-slate-300 disabled:opacity-40"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <div className="hidden sm:flex items-center gap-0.5 p-0.5 rounded-lg bg-stone-200/70 dark:bg-slate-800/80">
            {(
              [
                { id: 'original', label: 'Raw' },
                { id: 'enhanced', label: 'CLAHE' },
                { id: 'binarized', label: 'Binarize' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setFilterMode(opt.id)}
                className={`px-2 py-1 text-[11px] font-mono rounded-md transition-colors ${
                  filterMode === opt.id
                    ? 'bg-white dark:bg-slate-950 text-slate-950 dark:text-white shadow-2xs'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowBoxes((v) => !v)}
            className={`px-2.5 py-1 text-xs font-medium rounded-md border inline-flex items-center gap-1 ${
              showBoxes
                ? 'border-blue-300 bg-blue-50 text-blue-800 dark:border-blue-800 dark:bg-blue-950/50 dark:text-blue-300'
                : 'border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-400'
            }`}
          >
            {showBoxes ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            <span>Boxes</span>
          </button>

          <div className="flex items-center border border-slate-200 dark:border-slate-700 rounded-md bg-white dark:bg-slate-900">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(60, z - 15))}
              aria-label="Zoom out"
              className="p-1.5 text-slate-600 dark:text-slate-300 hover:bg-stone-100 dark:hover:bg-slate-800"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <span className="px-2 font-mono text-[11px] tabular-nums">{zoom}%</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(200, z + 15))}
              aria-label="Zoom in"
              className="p-1.5 text-slate-600 dark:text-slate-300 hover:bg-stone-100 dark:hover:bg-slate-800"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(100)}
              aria-label="Reset zoom"
              className="p-1.5 text-slate-500 border-l border-slate-200 dark:border-slate-700"
            >
              <RotateCcw className="h-3 w-3" />
            </button>
          </div>
        </div>
      </div>

      {/* Optical Surface */}
      <div className="flex-1 overflow-auto optical-canvas-grid p-4 thin-scroll">
        <div className="max-w-2xl mx-auto">
          <div className="relative bg-white dark:bg-slate-950 border border-slate-300/90 dark:border-slate-700 rounded-md overflow-hidden shadow-xs">
            {loadingPreview ? (
              <div className="aspect-[1/1.41] flex items-center justify-center text-xs text-slate-500">
                Rendering page {currentPageNum}...
              </div>
            ) : !previewUrl ? (
              <div className="aspect-[1/1.41] flex flex-col items-center justify-center gap-2 p-6 text-center text-slate-500 bg-stone-50 dark:bg-slate-900/50">
                <ImageOff className="h-7 w-7 text-slate-400" />
                <p className="text-xs font-medium">Page preview unavailable</p>
              </div>
            ) : (
              <div
                className="relative w-full origin-top transition-transform duration-150"
                style={{
                  transform: `scale(${zoom / 100})`,
                  filter: filterCss(),
                }}
              >
                <img
                  src={previewUrl}
                  alt={`Document page ${currentPageNum}`}
                  className="w-full h-auto block select-none"
                  draggable={false}
                />

                {showBoxes && (
                  <div className="absolute inset-0">
                    {activeOverlay === 'entities' &&
                      pageEntities.map((ent, idx) => {
                        const isSel = selectedIndex === idx;
                        const tone = isSel
                          ? 'border-blue-700 bg-blue-600/20 ring-2 ring-blue-700 z-30'
                          : ent.validation_status === 'warning'
                            ? 'border-amber-600 bg-amber-500/15 hover:bg-amber-500/25 z-20'
                            : 'border-emerald-600/80 bg-emerald-500/10 hover:bg-emerald-500/20 z-10';
                        return (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => onSelectItem(idx)}
                            style={toStyle(ent.bbox)}
                            title={`${ent.entity_type}: ${ent.normalized}`}
                            className={`absolute border-[1.5px] rounded-[2px] cursor-pointer ${tone}`}
                          >
                            {isSel && (
                              <span className="pointer-events-none absolute -top-5 left-0 px-1.5 py-0.5 rounded-xs bg-slate-950 text-white font-mono text-[10px] whitespace-nowrap">
                                {ent.entity_type} · {Math.round(ent.confidence * 100)}%
                              </span>
                            )}
                          </button>
                        );
                      })}

                    {activeOverlay === 'keyvalues' &&
                      pageKvs.map((kv, idx) => {
                        const isSel = selectedIndex === idx;
                        return (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => onSelectItem(idx)}
                            style={toStyle(kv.value_bbox)}
                            title={`${kv.label_text}: ${kv.value_text}`}
                            className={`absolute border-[1.5px] rounded-[2px] cursor-pointer ${
                              isSel
                                ? 'border-blue-700 bg-blue-600/20 ring-2 ring-blue-700 z-30'
                                : 'border-blue-600/70 bg-blue-500/10 hover:bg-blue-500/20 z-10'
                            }`}
                          />
                        );
                      })}

                    {activeOverlay === 'lines' &&
                      pageLines.map((line, idx) => {
                        const isSel = selectedIndex === idx;
                        return (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => onSelectItem(idx)}
                            style={toStyle(line.bbox)}
                            title={line.text}
                            className={`absolute border rounded-[2px] cursor-pointer ${
                              isSel
                                ? 'border-blue-700 bg-blue-600/20 ring-1 ring-blue-700 z-30'
                                : 'border-slate-500/50 bg-slate-400/5 hover:bg-blue-500/15 z-10'
                            }`}
                          />
                        );
                      })}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
