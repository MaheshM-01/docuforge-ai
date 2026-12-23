import { useState, type FormEvent } from 'react';
import { ShieldCheck, CheckCircle2, XCircle, Sparkles } from 'lucide-react';
import type { ProcessedDocumentSession, ValidationResponse } from '../types/docuforge';
import { validateDocumentRules } from '../api/docuforgeClient';
import { StatusBadge } from '../components/ui/StatusBadge';

interface ValidatorViewProps {
  activeSession: ProcessedDocumentSession | null;
}

export function ValidatorView({ activeSession }: ValidatorViewProps) {
  const [gstin, setGstin] = useState('27AABCB1518L1ZS');
  const [pan, setPan] = useState('AABCB1518L');
  const [subtotal, setSubtotal] = useState('1000');
  const [taxAmount, setTaxAmount] = useState('180');
  const [totalAmount, setTotalAmount] = useState('1180');
  const [result, setResult] = useState<ValidationResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const populateFromDoc = () => {
    if (!activeSession) return;
    const ents = activeSession.pipeline.entities;
    const g = ents.find((e) => e.entity_type === 'gstin');
    const p = ents.find((e) => e.entity_type === 'pan');
    if (g) setGstin(g.normalized);
    if (p) setPan(p.normalized);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const resp = await validateDocumentRules({
        gstin: gstin.trim() || undefined,
        pan: pan.trim() || undefined,
        subtotal: subtotal ? parseFloat(subtotal) : undefined,
        tax_amount: taxAmount ? parseFloat(taxAmount) : undefined,
        total_amount: totalAmount ? parseFloat(totalAmount) : undefined,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Validation request failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Deterministic Compliance &amp; Math Validator
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Executes live ISO 7064 Mod 11,10 GSTIN checksum, PAN syntax check, and invoice arithmetic reconciliation via <code className="font-mono">POST /v1/validate</code>.
          </p>
        </div>

        {activeSession && (
          <button
            type="button"
            onClick={populateFromDoc}
            className="h-9 px-3.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-semibold inline-flex items-center gap-1.5 hover:bg-stone-50 dark:hover:bg-slate-800"
          >
            <Sparkles className="h-3.5 w-3.5 text-blue-700 dark:text-blue-400" />
            <span>Pull Entities from {activeSession.pipeline.filename}</span>
          </button>
        )}
      </div>

      {error && (
        <div className="p-3.5 rounded-xl border border-red-200 bg-red-50 dark:border-red-900/60 dark:bg-red-950/40 text-xs text-red-800 dark:text-red-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <form
          onSubmit={handleSubmit}
          className="lg:col-span-6 bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4"
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="block text-xs">
              <span className="font-mono text-[11px] uppercase text-slate-500">
                GSTIN (15-Char ISO 7064)
              </span>
              <input
                type="text"
                value={gstin}
                onChange={(e) => setGstin(e.target.value.toUpperCase())}
                className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 font-mono text-slate-950 dark:text-white"
              />
            </label>
            <label className="block text-xs">
              <span className="font-mono text-[11px] uppercase text-slate-500">
                PAN (10-Char Permanent Account)
              </span>
              <input
                type="text"
                value={pan}
                onChange={(e) => setPan(e.target.value.toUpperCase())}
                className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 font-mono text-slate-950 dark:text-white"
              />
            </label>
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs">
            <label className="block">
              <span className="font-mono text-[11px] uppercase text-slate-500">Subtotal</span>
              <input
                type="number"
                step="0.01"
                value={subtotal}
                onChange={(e) => setSubtotal(e.target.value)}
                className="mt-1 w-full h-9 px-2.5 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 font-mono"
              />
            </label>
            <label className="block">
              <span className="font-mono text-[11px] uppercase text-slate-500">Tax Amt</span>
              <input
                type="number"
                step="0.01"
                value={taxAmount}
                onChange={(e) => setTaxAmount(e.target.value)}
                className="mt-1 w-full h-9 px-2.5 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 font-mono"
              />
            </label>
            <label className="block">
              <span className="font-mono text-[11px] uppercase text-slate-500">Total Amt</span>
              <input
                type="number"
                step="0.01"
                value={totalAmount}
                onChange={(e) => setTotalAmount(e.target.value)}
                className="mt-1 w-full h-9 px-2.5 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 font-mono"
              />
            </label>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full h-10 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold inline-flex items-center justify-center gap-2 disabled:opacity-50"
          >
            <ShieldCheck className="h-4 w-4" />
            <span>{busy ? 'Evaluating...' : 'Validate Against Backend Rules'}</span>
          </button>
        </form>

        <section className="lg:col-span-6 bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-200 dark:border-slate-800 pb-3">
            <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white">
              Verification Result
            </h3>
            {result && <StatusBadge status={result.is_valid ? 'PASS' : 'FAIL'} compact />}
          </div>

          {!result ? (
            <p className="text-xs text-slate-500 py-8 text-center">
              Submit the form to execute real checksum and balance validation on FastAPI.
            </p>
          ) : (
            <div className="space-y-3 text-xs">
              {Object.entries(result.field_results).map(([k, v]) => (
                <div
                  key={k}
                  className="p-3 rounded-lg border border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2"
                >
                  <div>
                    <span className="font-mono text-[10px] uppercase text-slate-500 block">{k}</span>
                    <span className="font-mono font-semibold text-slate-950 dark:text-white">
                      {v.value}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 font-mono text-[11px]">
                    {v.is_valid ? (
                      <>
                        <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                        <span className="text-emerald-700 dark:text-emerald-400">Valid</span>
                      </>
                    ) : (
                      <>
                        <XCircle className="h-4 w-4 text-red-600" />
                        <span className="text-red-700 dark:text-red-400">
                          {v.reason || 'Invalid'}
                        </span>
                      </>
                    )}
                  </div>
                </div>
              ))}

              {result.mathematical_balance && (
                <div className="p-3 rounded-lg border border-slate-200 dark:border-slate-800 bg-stone-50 dark:bg-slate-900 space-y-1 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <span>Subtotal + Tax</span>
                    <span>{result.mathematical_balance.computed_total.toFixed(2)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Provided Total</span>
                    <span>{result.mathematical_balance.provided_total.toFixed(2)}</span>
                  </div>
                  <div className="flex justify-between font-bold pt-1 border-t border-slate-200 dark:border-slate-800">
                    <span>Discrepancy</span>
                    <span
                      className={
                        result.mathematical_balance.is_balanced
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : 'text-red-700 dark:text-red-400'
                      }
                    >
                      {result.mathematical_balance.discrepancy.toFixed(2)} (
                      {result.mathematical_balance.is_balanced ? 'Balanced' : 'Mismatch'})
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
