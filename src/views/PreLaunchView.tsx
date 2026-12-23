import { useEffect, useState, type FormEvent } from 'react';
import {
  CheckCircle2,
  FileText,
  Table2,
  Building2,
  ArrowUpRight,
  Clock,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { PreBookResponse, PreBookStats } from '../types/docuforge';
import { getPrebookStats, submitPilotPrebooking } from '../api/docuforgeClient';
import { StatusBadge } from '../components/ui/StatusBadge';

interface PreLaunchViewProps {
  onOpenWorkbench: () => void;
  onOpenUpload: () => void;
}

const SUPPORTED_FORMATS = [
  {
    name: 'Digital Vector PDFs (.pdf)',
    mode: 'digital_pdf',
    detail: 'Direct PyMuPDF vector coordinate extraction with zero OCR latency penalty.',
    status: 'LIVE NOW',
  },
  {
    name: 'Scanned & Camera PDFs (.pdf)',
    mode: 'scanned_pdf / image_pdf',
    detail: 'OpenCV adaptive preprocessing (deskew + CLAHE) + PaddleOCR recognition.',
    status: 'LIVE NOW',
  },
  {
    name: 'Tabular PDFs & Ledgers (.pdf)',
    mode: 'table_pdf',
    detail: 'Lattice vector line detection + coordinate row/column clustering to Markdown.',
    status: 'LIVE NOW',
  },
  {
    name: 'Raster Images (.jpg, .png, .tiff, .bmp, .webp)',
    mode: 'ocr_raster',
    detail: 'Single-page mobile receipts, invoices, payment slips, and dispatch documents.',
    status: 'LIVE NOW',
  },
];

const SUPPORTED_DOC_TYPES = [
  {
    category: 'GST Tax Invoices & Vendor Bills',
    extracts: 'GSTIN (15-char), PAN, Invoice No, Date, HSN/SAC, Subtotal, Tax, Grand Total, Line Tables',
    outputs: 'Tally Prime Purchase Voucher XML, ISO 7064 Mod 11,10 Validation, JSON, Markdown',
  },
  {
    category: 'Purchase Orders (PO) & Quotations',
    extracts: 'PO Number, Billed To, Sold By, Item Tables, HSN/SAC, Tax & Total Amounts',
    outputs: '2D Key-Value Raycasting JSON, GFM Tables, Arithmetic Balance Check',
  },
  {
    category: 'Banking Slips & Settlement Advice',
    extracts: 'IFSC Code, Transaction Dates, INR Amounts, Multi-column Ledger Rows',
    outputs: 'Structured JSON, Markdown Tables',
  },
  {
    category: 'Enterprise Multi-Column PDFs & Manuals',
    extracts: 'XY-Cut topological reading order across multi-column layouts without text scrambling',
    outputs: 'Universal Markdown (.md) ready for AI Search & RAG vector pipelines',
  },
];

const TARGET_VERTICALS = [
  {
    sector: 'Chartered Accountants & Tax Firms',
    workflow: 'Batch GST bills -> Mod-36 GSTIN checksum & math balance -> 1-click Tally Prime XML.',
    fit: 'High Fit',
  },
  {
    sector: 'Manufacturing & SME Wholesale (AP)',
    workflow: 'Supplier invoices & POs -> 2D Key-Value & HSN table extraction -> ERP JSON/XML.',
    fit: 'High Fit',
  },
  {
    sector: 'Logistics, Fleet & Construction',
    workflow: 'Mobile-captured freight, diesel & GST invoices -> OpenCV deskew + CLAHE -> Structured data.',
    fit: 'High Fit',
  },
  {
    sector: 'D2C Retail & Multi-Store Distribution',
    workflow: 'Vendor statements & rate sheets -> Lattice + cluster table extraction -> Clean CSV/JSON.',
    fit: 'High Fit',
  },
  {
    sector: 'Fintech & NBFC Underwriting',
    workflow: 'Automated REST ingestion (/v1/ocr, /v1/extract, /v1/validate) for GSTIN, PAN, IFSC & totals.',
    fit: 'API Ready',
  },
  {
    sector: 'Enterprise AI & RAG Teams',
    workflow: 'XY-Cut reading-order preservation -> Universal Markdown (.md) export with zero LLM token burn.',
    fit: 'API Ready',
  },
];

const BUSINESS_OPTIONS = [
  'Chartered Accountant / Tax Consultancy',
  'SME Wholesale / Manufacturing (Accounts Payable)',
  'Logistics / Fleet / Supply Chain',
  'Retail / D2C Chain',
  'Fintech / NBFC Underwriting',
  'AI / Enterprise RAG Team',
  'Other',
];

export function PreLaunchView({ onOpenWorkbench, onOpenUpload }: PreLaunchViewProps) {
  const [stats, setStats] = useState<PreBookStats | null>(null);
  const [orgName, setOrgName] = useState('');
  const [contactName, setContactName] = useState('');
  const [email, setEmail] = useState('');
  const [phone, setPhone] = useState('');
  const [vertical, setVertical] = useState(BUSINESS_OPTIONS[0]);
  const [volume, setVolume] = useState('1,000 - 10,000 docs / month');
  const [useCase, setUseCase] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmed, setConfirmed] = useState<PreBookResponse | null>(null);

  useEffect(() => {
    getPrebookStats()
      .then(setStats)
      .catch(() => {
        // Non-blocking if stats unavailable
      });
  }, []);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const resp = await submitPilotPrebooking({
        organization_name: orgName.trim(),
        contact_name: contactName.trim(),
        contact_email: email.trim(),
        phone: phone.trim() || undefined,
        business_vertical: vertical,
        monthly_document_volume: volume,
        primary_use_case: useCase.trim(),
      });
      setConfirmed(resp);
      setOrgName('');
      setContactName('');
      setEmail('');
      setPhone('');
      setUseCase('');
      getPrebookStats().then(setStats).catch(() => {});
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to submit pre-booking request.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Pre-Launch Header */}
      <div className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-wrap items-center justify-between gap-5">
        <div className="max-w-3xl space-y-2">
          <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-md border border-blue-200 bg-blue-50/80 dark:border-blue-900/60 dark:bg-blue-950/40 text-blue-800 dark:text-blue-300 font-mono text-[11px] font-semibold uppercase tracking-wider">
            <Sparkles className="h-3.5 w-3.5" />
            <span>Early Access · Pre-Launch Pilot Enrollment</span>
          </div>
          <h2 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-slate-950 dark:text-white">
            DocuForge AI: On-Premise Document-to-Action Engine
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
            India-first document intelligence built for CA firms, finance ops, and enterprise RAG teams. Zero cloud LLM token cost — powered by adaptive PyMuPDF/OpenCV triage, XY-Cut spatial layout sorting, deterministic Mod-36 GSTIN validation, and Tally Prime XML compilation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onOpenUpload}
            className="h-10 px-4 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <span>Test Live Engine Now</span>
            <ArrowUpRight className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onOpenWorkbench}
            className="h-10 px-4 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-semibold text-slate-800 dark:text-slate-200 hover:bg-stone-50 dark:hover:bg-slate-800"
          >
            Open Workbench
          </button>
        </div>
      </div>

      {/* Capabilities Strip */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left 7 cols: Supported Documents & Business Verticals */}
        <div className="lg:col-span-7 space-y-6">
          {/* Supported File Formats */}
          <section className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white flex items-center gap-2">
                <FileText className="h-4 w-4 text-blue-700 dark:text-blue-400" />
                <span>Supported File Inputs &amp; Triage Modes</span>
              </h3>
              <span className="font-mono text-[11px] text-slate-500">4 Routes · 7 Formats</span>
            </div>
            <div className="divide-y divide-slate-200 dark:divide-slate-800">
              {SUPPORTED_FORMATS.map((fmt) => (
                <div key={fmt.name} className="px-5 py-3.5 flex items-start justify-between gap-4">
                  <div>
                    <p className="text-xs font-semibold text-slate-950 dark:text-white">
                      {fmt.name}{' '}
                      <code className="ml-1.5 font-mono text-[10px] text-blue-700 dark:text-blue-400">
                        [{fmt.mode}]
                      </code>
                    </p>
                    <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">{fmt.detail}</p>
                  </div>
                  <StatusBadge status="PASS" compact />
                </div>
              ))}
            </div>
          </section>

          {/* Supported Business Documents */}
          <section className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white flex items-center gap-2">
                <Table2 className="h-4 w-4 text-blue-700 dark:text-blue-400" />
                <span>Supported Document Categories &amp; Extractions</span>
              </h3>
            </div>
            <div className="divide-y divide-slate-200 dark:divide-slate-800">
              {SUPPORTED_DOC_TYPES.map((doc) => (
                <div key={doc.category} className="p-4 space-y-1.5 text-xs">
                  <p className="font-semibold text-slate-950 dark:text-white">{doc.category}</p>
                  <p className="text-slate-600 dark:text-slate-400">
                    <span className="font-mono text-[10px] uppercase text-slate-500 mr-1.5">Extracts:</span>
                    {doc.extracts}
                  </p>
                  <p className="text-slate-600 dark:text-slate-400">
                    <span className="font-mono text-[10px] uppercase text-slate-500 mr-1.5">Compiles:</span>
                    {doc.outputs}
                  </p>
                </div>
              ))}
            </div>
          </section>

          {/* Target Business Verticals */}
          <section className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white flex items-center gap-2">
                <Building2 className="h-4 w-4 text-blue-700 dark:text-blue-400" />
                <span>Businesses Ready for Deployment</span>
              </h3>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 divide-y sm:divide-y-0 sm:gap-px bg-slate-200 dark:bg-slate-800">
              {TARGET_VERTICALS.map((v) => (
                <div key={v.sector} className="bg-white dark:bg-[#0E131E] p-4 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-bold text-slate-950 dark:text-white">{v.sector}</p>
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-900/60 shrink-0">
                      {v.fit}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                    {v.workflow}
                  </p>
                </div>
              ))}
            </div>
          </section>

          {/* Transparent Release Boundaries */}
          <section className="bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-3 text-xs">
            <h3 className="font-display text-sm font-bold text-slate-950 dark:text-white flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-amber-600" />
              <span>Pre-Launch Transparency: Live Core vs Pilot Roadmap</span>
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <p className="font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                  READY TODAY (CORE ENGINE)
                </p>
                <ul className="space-y-1 text-slate-600 dark:text-slate-400 list-disc list-inside">
                  <li>PDF &amp; Image ingestion + visual ROI overlay</li>
                  <li>XY-Cut reading order &amp; Markdown export</li>
                  <li>GSTIN Mod-36, PAN &amp; Tax math checks</li>
                  <li>Tally Prime summary Purchase XML</li>
                </ul>
              </div>
              <div className="space-y-1.5">
                <p className="font-mono text-[11px] font-semibold text-amber-700 dark:text-amber-400">
                  PILOT COHORT ROADMAP
                </p>
                <ul className="space-y-1 text-slate-600 dark:text-slate-400 list-disc list-inside">
                  <li>Multi-line Tally inventory item XML mapping</li>
                  <li>Multi-tenant API keys &amp; usage billing</li>
                  <li>WhatsApp / IMAP webhook batch connectors</li>
                  <li>Azure GPU VLM fallback for cursive bills</li>
                </ul>
              </div>
            </div>
          </section>
        </div>

        {/* Right 5 cols: Real Persistent Pilot Pre-Booking Form */}
        <section className="lg:col-span-5 bg-white dark:bg-[#0E131E] border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden sticky top-20">
          <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2 bg-stone-50/70 dark:bg-slate-900/50">
            <div>
              <h3 className="font-display text-base font-bold text-slate-950 dark:text-white">
                Pre-Book Founding Pilot Slot
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Saves directly to backend waitlist ledger (<code className="font-mono">/v1/prebook</code>).
              </p>
            </div>
            {stats && (
              <span className="inline-flex items-center gap-1 font-mono text-[11px] px-2 py-1 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300">
                <Clock className="h-3 w-3 text-blue-700 dark:text-blue-400" />
                {stats.total_prebookings} booked
              </span>
            )}
          </div>

          <form onSubmit={handleSubmit} className="p-5 space-y-4 text-xs">
            {confirmed && (
              <div className="p-3.5 rounded-lg border border-emerald-200 bg-emerald-50 dark:border-emerald-900/60 dark:bg-emerald-950/40 text-emerald-900 dark:text-emerald-200 space-y-1">
                <div className="flex items-center gap-1.5 font-semibold">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                  <span>Pre-Booking Confirmed · #{confirmed.queue_position}</span>
                </div>
                <p className="font-mono text-[11px]">{confirmed.booking_id}</p>
                <p>{confirmed.message}</p>
              </div>
            )}

            {error && (
              <div className="p-3 rounded-lg border border-red-200 bg-red-50 dark:border-red-900/60 dark:bg-red-950/40 text-red-800 dark:text-red-300">
                {error}
              </div>
            )}

            <label className="block">
              <span className="font-semibold text-slate-700 dark:text-slate-300">
                Company / Firm Name *
              </span>
              <input
                required
                minLength={2}
                type="text"
                placeholder="e.g. Sri Murugan & Associates CA"
                value={orgName}
                onChange={(e) => setOrgName(e.target.value)}
                className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
              />
            </label>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-300">
                  Contact Name *
                </span>
                <input
                  required
                  minLength={2}
                  type="text"
                  placeholder="Your full name"
                  value={contactName}
                  onChange={(e) => setContactName(e.target.value)}
                  className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
                />
              </label>

              <label className="block">
                <span className="font-semibold text-slate-700 dark:text-slate-300">
                  Phone / WhatsApp
                </span>
                <input
                  type="tel"
                  placeholder="+91 98XXXXXXXX"
                  value={phone}
                  onChange={(e) => setPhone(e.target.value)}
                  className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
                />
              </label>
            </div>

            <label className="block">
              <span className="font-semibold text-slate-700 dark:text-slate-300">
                Work Email *
              </span>
              <input
                required
                type="email"
                placeholder="founder@company.in"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
              />
            </label>

            <label className="block">
              <span className="font-semibold text-slate-700 dark:text-slate-300">
                Business Vertical *
              </span>
              <select
                value={vertical}
                onChange={(e) => setVertical(e.target.value)}
                className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
              >
                {BUSINESS_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-slate-700 dark:text-slate-300">
                Estimated Monthly Document Volume *
              </span>
              <select
                value={volume}
                onChange={(e) => setVolume(e.target.value)}
                className="mt-1 w-full h-9 px-3 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
              >
                <option value="Under 1,000 docs / month">Under 1,000 docs / month</option>
                <option value="1,000 - 10,000 docs / month">1,000 - 10,000 docs / month</option>
                <option value="10,000 - 50,000 docs / month">10,000 - 50,000 docs / month</option>
                <option value="50,000+ docs / month (On-Prem)">50,000+ docs / month (On-Prem Appliance)</option>
              </select>
            </label>

            <label className="block">
              <span className="font-semibold text-slate-700 dark:text-slate-300">
                Document Types &amp; Target Integration *
              </span>
              <textarea
                required
                rows={3}
                placeholder="e.g. Monthly 2,500 GST supplier bills into Tally Prime XML, plus PDF table extraction..."
                value={useCase}
                onChange={(e) => setUseCase(e.target.value)}
                className="mt-1 w-full p-2.5 rounded-md border border-slate-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-900 text-slate-950 dark:text-white"
              />
            </label>

            <button
              type="submit"
              disabled={busy}
              className="w-full h-10 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold transition-colors disabled:opacity-50"
            >
              {busy ? 'Reserving Pilot Slot...' : 'Reserve Early-Access Pre-Booking'}
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
