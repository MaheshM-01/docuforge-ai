import { useEffect, useState } from 'react';
import { Copy, Check, Download, Loader2 } from 'lucide-react';
import type { ProcessedDocumentSession } from '../types/docuforge';
import { exportDocumentContent } from '../api/docuforgeClient';

interface ExportCompilerViewProps {
  activeSession: ProcessedDocumentSession | null;
}

type ExportFormat = 'markdown' | 'tally_xml' | 'json';

export function ExportCompilerView({ activeSession }: ExportCompilerViewProps) {
  const [format, setFormat] = useState<ExportFormat>('markdown');
  const [content, setContent] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    if (!activeSession) {
      setContent('');
      return;
    }

    if (format === 'markdown') {
      setContent(activeSession.pipeline.universal_markdown);
      setError(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    exportDocumentContent(activeSession.file, format)
      .then((txt) => {
        if (!cancelled) setContent(txt);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Export compilation failed');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeSession, format]);

  const handleCopy = async () => {
    if (!content) return;
    await navigator.clipboard.writeText(content);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    if (!content || !activeSession) return;
    const ext = format === 'markdown' ? 'md' : format === 'tally_xml' ? 'xml' : 'json';
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = window.document.createElement('a');
    a.href = url;
    a.download = `${activeSession.pipeline.filename.replace(/\.[^.]+$/, '')}.${ext}`;
    window.document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Universal Export Compiler
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Compiles processed documents into Universal Markdown, Tally Prime Purchase Voucher XML, or structured JSON via <code className="font-mono">POST /v1/export</code>.
          </p>
        </div>

        {activeSession && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              disabled={!content || loading}
              className="h-9 px-3 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-semibold inline-flex items-center gap-1.5"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              type="button"
              onClick={handleDownload}
              disabled={!content || loading}
              className="h-9 px-3.5 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold inline-flex items-center gap-1.5"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download</span>
            </button>
          </div>
        )}
      </div>

      {/* Format Tabs */}
      <div className="flex items-center gap-1 p-1 rounded-xl bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 w-fit">
        {(
          [
            { id: 'markdown', label: 'Universal Markdown (.md)' },
            { id: 'tally_xml', label: 'Tally Prime XML (.xml)' },
            { id: 'json', label: 'Structured JSON (.json)' },
          ] as const
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setFormat(item.id)}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
              format === item.id
                ? 'bg-blue-700 text-white'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-950 dark:hover:text-white'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="p-3.5 rounded-xl border border-red-200 bg-red-50 dark:border-red-900/60 dark:bg-red-950/40 text-xs text-red-800 dark:text-red-300">
          {error}
        </div>
      )}

      <div className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        {!activeSession ? (
          <p className="p-10 text-center text-xs text-slate-500">
            Process a document first in Document Workbench to compile its export artifacts.
          </p>
        ) : loading ? (
          <div className="p-12 flex items-center justify-center gap-2 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-blue-700" />
            <span>Compiling {format} on FastAPI backend...</span>
          </div>
        ) : (
          <pre className="p-5 font-mono text-xs text-slate-800 dark:text-slate-200 overflow-x-auto max-h-[620px] thin-scroll whitespace-pre-wrap">
            {content}
          </pre>
        )}
      </div>
    </div>
  );
}
