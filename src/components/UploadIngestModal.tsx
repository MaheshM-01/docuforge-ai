import { useRef, useState } from 'react';
import { Upload, X, Loader2 } from 'lucide-react';
import type { ProcessedDocumentSession } from '../types/docuforge';
import {
  processOcrPipeline,
  renderPagePreviewUrl,
  validateDocumentRules,
} from '../api/docuforgeClient';

interface UploadIngestModalProps {
  isOpen: boolean;
  onClose: () => void;
  onProcessed: (doc: ProcessedDocumentSession) => void;
}

export function UploadIngestModal({ isOpen, onClose, onProcessed }: UploadIngestModalProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [stageText, setStageText] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleFile = async (file: File | null) => {
    if (!file) return;
    setErrorMsg(null);
    setBusy(true);
    setStageText('Running Document Triage, OpenCV conditioning & OCR/Vector extraction...');

    try {
      const pipeline = await processOcrPipeline(file);

      setStageText('Rendering visual page preview for bounding-box verification...');
      let page1Url = '';
      if (file.type.startsWith('image/')) {
        page1Url = URL.createObjectURL(file);
      } else {
        try {
          page1Url = await renderPagePreviewUrl(file, 1);
        } catch {
          page1Url = '';
        }
      }

      // Auto-validate GSTIN/PAN if extracted
      const gst = pipeline.entities.find((e) => e.entity_type === 'gstin')?.normalized;
      const pan = pipeline.entities.find((e) => e.entity_type === 'pan')?.normalized;
      let validation = null;
      if (gst || pan) {
        try {
          validation = await validateDocumentRules({ gstin: gst, pan });
        } catch {
          validation = null;
        }
      }

      const sessionDoc: ProcessedDocumentSession = {
        id: `doc_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        file,
        pipeline,
        pagePreviewUrls: page1Url ? { 1: page1Url } : {},
        validation,
        createdAt: new Date().toISOString(),
      };

      onProcessed(sessionDoc);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Document processing failed');
    } finally {
      setBusy(false);
      setStageText('');
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="upload-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/60 backdrop-blur-[1px]"
    >
      <div className="w-full max-w-lg bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden shadow-xl">
        <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <div>
            <h2 id="upload-modal-title" className="font-display text-base font-bold text-slate-950 dark:text-white">
              Process Document via DocuForge Pipeline
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Executes <code className="font-mono">POST /v1/ocr</code> (Triage, XY-Cut, Raycasting, Tables &amp; Markdown).
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={onClose}
            aria-label="Close modal"
            className="p-1.5 text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white rounded-md"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (!busy) handleFile(e.dataTransfer.files?.[0] ?? null);
            }}
            onClick={() => !busy && inputRef.current?.click()}
            className="border-2 border-dashed border-slate-300 dark:border-slate-700 hover:border-blue-600 rounded-lg p-8 text-center cursor-pointer transition-colors bg-stone-50/70 dark:bg-slate-900/40"
          >
            <input
              ref={inputRef}
              type="file"
              accept=".pdf,.jpg,.jpeg,.png,.tiff,.bmp,.webp"
              onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
              className="hidden"
            />
            {busy ? (
              <div className="flex flex-col items-center gap-2.5">
                <Loader2 className="h-7 w-7 text-blue-700 animate-spin" />
                <p className="text-xs font-medium text-slate-700 dark:text-slate-300">{stageText}</p>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-2">
                <Upload className="h-7 w-7 text-slate-400" />
                <p className="text-sm font-semibold text-slate-900 dark:text-white">
                  Drop PDF, Invoice, PO, Receipt, or Image
                </p>
                <p className="text-xs text-slate-500">
                  Max 35 MB · Digital vector PDFs and scanned raster documents supported
                </p>
              </div>
            )}
          </div>

          {errorMsg && (
            <div className="p-3 rounded-lg border border-red-200 bg-red-50 dark:border-red-900/60 dark:bg-red-950/40 text-xs text-red-800 dark:text-red-300">
              {errorMsg}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
