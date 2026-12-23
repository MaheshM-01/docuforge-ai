import { useEffect, useState, type FormEvent } from 'react';
import {
  ArrowUpRight,
  Plus,
  CheckCircle2,
  ShieldCheck,
  Terminal,
  Upload,
  Clock,
  FileText,
  Layers,
} from 'lucide-react';
import heroSculpture from '../assets/hero-sculpture.jpg';
import type { HealthResponse, PreBookResponse, PreBookStats } from '../types/docuforge';
import { getPrebookStats, submitPilotPrebooking } from '../api/docuforgeClient';

interface LandingShowcaseViewProps {
  health: HealthResponse | null;
  backendHealthy: boolean | null;
  onEnterConsole: () => void;
  onQuickUpload: () => void;
}

type DemoTab = 'invoice' | 'rag' | 'banking';

const TRACE_DEMOS: Record<
  DemoTab,
  {
    label: string;
    docTitle: string;
    pageBadge: string;
    fields: Array<{
      id: string;
      type: string;
      label: string;
      val: string;
      conf: string;
      boxClass: string;
    }>;
    codeTitle: string;
    codeSnippet: string;
    checks: Array<{ label: string; status: string }>;
  }
> = {
  invoice: {
    label: 'GST Invoice → Tally XML',
    docTitle: 'TAX INVOICE · SHRI LAKSHMI PRECISION WORKS',
    pageBadge: 'digital_pdf · 1 page · vector extract',
    fields: [
      {
        id: 'gstin',
        type: 'GSTIN ENTITY',
        label: 'Supplier GSTIN',
        val: '33AABCS4198K1Z8',
        conf: '99%',
        boxClass: 'border-emerald-600 bg-emerald-500/10 text-emerald-900',
      },
      {
        id: 'invno',
        type: 'KV RAYCAST',
        label: 'Invoice Number',
        val: 'SLPW/26-27/0842',
        conf: '98%',
        boxClass: 'border-blue-700 bg-blue-500/10 text-blue-950',
      },
      {
        id: 'table',
        type: 'TABLECELL',
        label: 'Line Items (HSN 8481)',
        val: '2 rows × 5 cols · ₹74,000.00',
        conf: '94%',
        boxClass: 'border-amber-600 bg-amber-500/10 text-amber-950',
      },
      {
        id: 'total',
        type: 'AMOUNT ENTITY',
        label: 'Grand Total (Incl. 18% GST)',
        val: '₹87,320.00',
        conf: '99%',
        boxClass: 'border-emerald-600 bg-emerald-500/10 text-emerald-900',
      },
    ],
    codeTitle: 'POST /v1/export?format=tally_xml',
    codeSnippet: `<ENVELOPE>
  <HEADER><TALLYREQUEST>Import Data</TALLYREQUEST></HEADER>
  <BODY><IMPORTDATA><REQUESTDATA>
    <TALLYMESSAGE xmlns:UDF="TallyUDF">
      <VOUCHER VCHTYPE="Purchase" ACTION="Create">
        <VOUCHERNUMBER>SLPW/26-27/0842</VOUCHERNUMBER>
        <PARTYGSTIN>33AABCS4198K1Z8</PARTYGSTIN>
        <ALLLEDGERENTRIES.LIST>
          <LEDGERNAME>Sundry Creditors</LEDGERNAME>
          <AMOUNT>87320.00</AMOUNT>
        </ALLLEDGERENTRIES.LIST>
      </VOUCHER>
    </TALLYMESSAGE>
  </REQUESTDATA></IMPORTDATA></BODY>
</ENVELOPE>`,
    checks: [
      { label: 'ISO 7064 Mod 11,10 Checksum', status: 'VALID' },
      { label: 'Tax Arithmetic (74,000 + 13,320)', status: '0.00 DIFF' },
      { label: 'Tally Prime Purchase Voucher', status: 'COMPILED' },
    ],
  },
  rag: {
    label: 'Multi-Column PDF → RAG Markdown',
    docTitle: 'SUPPLY CONTRACT · TWO-COLUMN TECHNICAL SCHEDULE',
    pageBadge: 'scanned_pdf · 12 pages · XY-Cut OCR',
    fields: [
      {
        id: 'col1',
        type: 'XY ORDER #01',
        label: 'Left Column Clauses',
        val: 'Section 4.1 Pricing & Escalation',
        conf: '95%',
        boxClass: 'border-blue-700 bg-blue-500/10 text-blue-950',
      },
      {
        id: 'col2',
        type: 'XY ORDER #02',
        label: 'Right Column SLA',
        val: 'Section 4.2 Dispatch Penalties',
        conf: '94%',
        boxClass: 'border-emerald-600 bg-emerald-500/10 text-emerald-900',
      },
      {
        id: 'tbl',
        type: 'TABLECELL',
        label: 'Schedule B Tariff Matrix',
        val: '6 rows × 4 cols · lattice_vector',
        conf: '92%',
        boxClass: 'border-amber-600 bg-amber-500/10 text-amber-950',
      },
    ],
    codeTitle: 'POST /v1/export?format=markdown',
    codeSnippet: `# supply_contract_2026.pdf
**Doc Type:** \`scanned_pdf\` | **Pages:** \`12\`

## Structured Tables
| Tier | HSN/SAC | Base Rate | GST |
|---|---|---|---|
| Freight Zone A | 996511 | 18,500.00 | 18% |

## Flow Text (Topological Reading Order)
### 4.1 Pricing & Escalation
All tariff revisions require 30 days prior written notice...`,
    checks: [
      { label: 'XY-Cut Column Separation', status: 'PRESERVED' },
      { label: 'GFM Table Alignment', status: '92% CONF' },
      { label: 'Zero LLM Token Cost', status: 'ON-PREM' },
    ],
  },
  banking: {
    label: 'Remittance Advice → Compliance JSON',
    docTitle: 'RTGS / NEFT VENDOR SETTLEMENT ADVICE',
    pageBadge: 'image_pdf · OpenCV Deskew + CLAHE',
    fields: [
      {
        id: 'ifsc',
        type: 'IFSC ENTITY',
        label: 'Remitter IFSC',
        val: 'HDFC0000240',
        conf: '99%',
        boxClass: 'border-emerald-600 bg-emerald-500/10 text-emerald-900',
      },
      {
        id: 'pan',
        type: 'PAN ENTITY',
        label: 'Beneficiary PAN',
        val: 'AABCS4198K',
        conf: '97%',
        boxClass: 'border-blue-700 bg-blue-500/10 text-blue-950',
      },
      {
        id: 'amt',
        type: 'AMOUNT ENTITY',
        label: 'Net Settled INR',
        val: '₹2,45,800.00',
        conf: '98%',
        boxClass: 'border-amber-600 bg-amber-500/10 text-amber-950',
      },
    ],
    codeTitle: 'POST /v1/extract',
    codeSnippet: `{
  "success": true,
  "quality_score": 0.94,
  "entities": [
    { "entity_type": "ifsc", "normalized": "HDFC0000240", "confidence": 0.99 },
    { "entity_type": "pan", "normalized": "AABCS4198K", "confidence": 0.97 },
    { "entity_type": "amount", "normalized": "245800.00", "confidence": 0.98 }
  ],
  "validation": { "pan_format": "VALID" }
}`,
    checks: [
      { label: 'OpenCV Deskew + CLAHE Contrast', status: 'APPLIED' },
      { label: 'PAN 10-Char Syntax Gate', status: 'VALID' },
      { label: 'Structured API Payload', status: 'READY' },
    ],
  },
};

const BUSINESS_VERTICALS = [
  {
    num: '01',
    name: 'Chartered Accountants & Tax Consultants',
    input: 'WhatsApp / Email GST Invoices (.pdf, .jpg, .png)',
    output: 'ISO 7064 Mod-36 GSTIN checks + 1-click Tally Prime XML',
  },
  {
    num: '02',
    name: 'Manufacturing & Wholesale Accounts Payable',
    input: 'Supplier Bills, Purchase Orders, HSN Rate Schedules',
    output: '2D Key-Value Raycasting + Table reconstruction to ERP JSON',
  },
  {
    num: '03',
    name: 'Logistics, Fleet & Construction Ops',
    input: 'Mobile photos of freight receipts, fuel & toll GST bills',
    output: 'OpenCV adaptive deskew & CLAHE binarization prior to OCR',
  },
  {
    num: '04',
    name: 'Multi-Store Retail & Distribution',
    input: 'Vendor statements, credit notes & tabular ledgers',
    output: 'Lattice vector & cluster table parser to Markdown / CSV-ready JSON',
  },
  {
    num: '05',
    name: 'Fintech & NBFC Underwriting APIs',
    input: 'High-volume settlement slips & GST filings via REST',
    output: 'Automated extraction of GSTIN, PAN, IFSC & math reconciliation',
  },
  {
    num: '06',
    name: 'Enterprise AI & RAG Engineering Teams',
    input: 'Multi-column policy PDFs, catalogs & scanned manuals',
    output: 'XY-Cut topological reading order compiled into Universal Markdown',
  },
];

const BUSINESS_OPTIONS = [
  'Chartered Accountant / Tax Consultancy',
  'SME Wholesale / Manufacturing (Accounts Payable)',
  'Logistics / Fleet / Supply Chain',
  'Retail / D2C Chain',
  'Fintech / NBFC Underwriting',
  'AI / Enterprise RAG Team',
];

export function LandingShowcaseView({
  health,
  backendHealthy,
  onEnterConsole,
  onQuickUpload,
}: LandingShowcaseViewProps) {
  const [activeDemo, setActiveDemo] = useState<DemoTab>('invoice');
  const [selectedFieldIdx, setSelectedFieldIdx] = useState<number>(0);

  // Live Pre-Book state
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
      .catch(() => {});
  }, []);

  const demo = TRACE_DEMOS[activeDemo];

  const handleSubmitPrebook = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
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
      setError(err instanceof Error ? err.message : 'Unable to save pre-booking.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#ECE7DD] text-[#141413] selection:bg-[#141413] selection:text-[#F4F1EA]">
      {/* Architectural Editorial Top Navigation */}
      <header className="sticky top-0 z-40 border-b border-[#141413]/12 bg-[#ECE7DD]/90 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-5 sm:px-8 h-16 flex items-center justify-between gap-4">
          <a href="#top" className="flex items-center gap-2.5">
            <div className="h-6 w-6 rounded-[4px] border border-[#141413] flex items-center justify-center">
              <div className="h-2.5 w-2.5 bg-[#141413]" />
            </div>
            <span className="font-display text-base font-bold tracking-tight">DOCUFORGE</span>
            <span className="hidden sm:inline font-mono text-[10px] tracking-widest uppercase text-[#141413]/55">
              // INFRA v{health?.version ?? '1.0'}
            </span>
          </a>

          <nav className="hidden md:flex items-center gap-7 font-mono text-[11px] uppercase tracking-widest text-[#141413]/75">
            <a href="#traceability" className="hover:text-[#141413] transition-colors">
              Traceability
            </a>
            <a href="#architecture" className="hover:text-[#141413] transition-colors">
              Triage Engine
            </a>
            <a href="#verticals" className="hover:text-[#141413] transition-colors">
              Verticals
            </a>
            <a href="#prebook" className="hover:text-[#141413] transition-colors">
              Pre-Book
            </a>
          </nav>

          <div className="flex items-center gap-3">
            <div className="hidden lg:flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider px-2.5 py-1 rounded-full border border-[#141413]/15 bg-[#F5F2EB]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backendHealthy === true
                    ? 'bg-emerald-700'
                    : backendHealthy === false
                      ? 'bg-red-700'
                      : 'bg-amber-600'
                }`}
              />
              <span>{backendHealthy ? 'API READY' : 'STANDBY'}</span>
            </div>

            <button
              type="button"
              onClick={onEnterConsole}
              className="hidden sm:inline-flex items-center gap-1 font-mono text-[11px] uppercase tracking-wider font-medium text-[#141413] hover:opacity-70 transition-opacity"
            >
              <span>Live Workbench</span>
              <ArrowUpRight className="h-3.5 w-3.5" />
            </button>

            <a
              href="#prebook"
              className="h-9 px-4 rounded-full bg-[#141413] text-[#F4F1EA] hover:bg-[#2A2A27] text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
            >
              <span>Request Access</span>
              <Plus className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      </header>

      {/* SECTION 1: MUSEUM ARCHITECTURAL HERO */}
      <section
        id="top"
        className="relative overflow-hidden border-b border-[#141413]/12 bg-[#EAE4D8]"
      >
        <div className="max-w-[1440px] mx-auto relative px-5 sm:px-10 pt-8 pb-16 sm:pb-24">
          {/* Corner Crosshairs & Margin Annotations */}
          <div className="flex items-start justify-between gap-6 font-mono text-[10px] tracking-[0.14em] uppercase text-[#141413]/65">
            <div className="space-y-3 max-w-[230px]">
              <div className="flex items-center gap-6">
                <span>DOCUMENT INTELLIGENCE</span>
                <span>[01]</span>
              </div>
              <p className="font-sans normal-case tracking-normal text-xs text-[#141413]/75 leading-relaxed">
                A deterministic operating layer connecting spatial layout triage, OCR extraction, GSTIN checksums, and ERP compilation.
              </p>
              <button
                type="button"
                onClick={onEnterConsole}
                className="inline-flex items-center gap-1 font-sans normal-case tracking-normal text-xs font-semibold text-[#141413] border-b border-[#141413]/40 pb-0.5 hover:border-[#141413]"
              >
                <span>Explore Live Platform</span>
                <ArrowUpRight className="h-3 w-3" />
              </button>
            </div>

            <div className="hidden sm:block text-right space-y-1.5">
              <div>[SPEC · DF-2026]</div>
              <div className="text-[#141413]/50">
                PYMUPDF VECTOR LAYER
                <br />
                OPENCV CLAHE + DESKEW
                <br />
                XY-CUT SPATIAL ENGINE
                <br />
                TALLY PRIME XML COMPILER
              </div>
            </div>
          </div>

          {/* Centered Hero Sculpture Blending Cleanly into Warm Stone */}
          <div className="relative max-w-4xl mx-auto -mt-4 sm:-mt-8">
            <div className="relative flex justify-center">
              <img
                src={heroSculpture}
                alt="DocuForge architectural travertine and fluted glass data layers"
                className="w-full max-w-[780px] h-auto object-contain select-none mix-blend-multiply"
              />
            </div>

            {/* Editorial Headline Anchored Below Sculpture */}
            <div className="relative -mt-12 sm:-mt-20 text-center space-y-5 px-2">
              <h1 className="font-display text-4xl sm:text-6xl lg:text-[64px] leading-[1.03] tracking-[-0.03em] text-[#141413]">
                <span className="font-normal block">Where Documents</span>
                <span className="font-bold block">Find Structure.</span>
              </h1>

              <p className="max-w-lg mx-auto text-sm sm:text-[15px] text-[#141413]/75 leading-relaxed">
                On-premise document intelligence transforming PDFs, GST bills, tables, and scans into audited JSON, Markdown, and Tally vouchers — without cloud LLM token fees.
              </p>

              <div className="pt-1 flex flex-wrap items-center justify-center gap-4">
                <a
                  href="#prebook"
                  className="h-11 px-6 rounded-full bg-[#141413] text-[#F4F1EA] hover:bg-[#2B2B28] text-xs font-semibold inline-flex items-center gap-2 transition-colors shadow-sm"
                >
                  <span>Request Founding Access</span>
                  <Plus className="h-3.5 w-3.5" />
                </a>

                <button
                  type="button"
                  onClick={onQuickUpload}
                  className="h-11 px-5 rounded-full border border-[#141413]/25 bg-[#F5F2EB]/80 hover:bg-white text-xs font-semibold text-[#141413] inline-flex items-center gap-1.5 transition-colors"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Test Your Document</span>
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Architectural Perimeter Marks Bottom */}
          <div className="mt-12 pt-4 border-t border-[#141413]/10 flex flex-wrap items-center justify-between gap-4 font-mono text-[10px] tracking-[0.14em] uppercase text-[#141413]/55">
            <span>+ SECTION A-1 // ZERO-LLM ON-PREM ENGINE</span>
            <span>INPUTS: .PDF · .JPG · .PNG · .TIFF · .WEBP</span>
            <span>OUTPUTS: TALLY XML · MARKDOWN · JSON +</span>
          </div>
        </div>
      </section>

      {/* SECTION 2: TRACEABLE MULTI-PANE INSPECTOR SHOWCASE */}
      <section id="traceability" className="py-20 sm:py-24 bg-[#F6F3EC] border-b border-[#141413]/12">
        <div className="max-w-[1440px] mx-auto px-5 sm:px-10 space-y-10">
          <div className="flex flex-wrap items-end justify-between gap-6">
            <div className="max-w-2xl space-y-2">
              <div className="font-mono text-[11px] uppercase tracking-widest text-[#141413]/55">
                [02] OPTICAL GROUNDING &amp; TRACEABILITY
              </div>
              <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-[#141413]">
                Every field is traceable — and routable.
              </h2>
              <p className="text-sm text-[#141413]/70 leading-relaxed">
                Click any highlighted region across digital PDFs, vendor bills, or tables to inspect exact normalized coordinates, validation rules, and compiled ERP payloads.
              </p>
            </div>

            <div className="flex flex-wrap gap-1.5 p-1 rounded-lg bg-[#E6E0D3] border border-[#141413]/10">
              {(Object.keys(TRACE_DEMOS) as DemoTab[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => {
                    setActiveDemo(key);
                    setSelectedFieldIdx(0);
                  }}
                  className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-colors ${
                    activeDemo === key
                      ? 'bg-[#141413] text-[#F4F1EA]'
                      : 'text-[#141413]/75 hover:text-[#141413]'
                  }`}
                >
                  {TRACE_DEMOS[key].label}
                </button>
              ))}
            </div>
          </div>

          {/* Authentic 3-Column Interactive Showcase Frame */}
          <div className="rounded-xl border border-[#141413]/15 bg-white shadow-[0_24px_60px_-24px_rgba(20,20,19,0.18)] overflow-hidden">
            {/* Browser/Console Chrome */}
            <div className="px-4 py-2.5 bg-[#FAF8F4] border-b border-[#141413]/10 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#141413]/70">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-[#141413]/20" />
                <span className="h-2.5 w-2.5 rounded-full bg-[#141413]/20" />
                <span className="font-semibold text-[#141413] ml-1">{demo.docTitle}</span>
              </div>
              <span className="px-2 py-0.5 rounded bg-[#EAE4D8] text-[#141413] text-[10px]">
                {demo.pageBadge}
              </span>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-[#141413]/10">
              {/* Pane 1: Segmented Fields */}
              <div className="lg:col-span-4 p-4 space-y-2.5 bg-[#FCFAF6]">
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/50 pb-1 border-b border-[#141413]/10">
                  Detected Layout Segments ({demo.fields.length})
                </div>
                {demo.fields.map((f, idx) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setSelectedFieldIdx(idx)}
                    className={`w-full text-left p-3 rounded-lg border transition-all ${
                      selectedFieldIdx === idx
                        ? `${f.boxClass} ring-1 ring-[#141413]/25 shadow-2xs`
                        : 'border-[#141413]/12 bg-white hover:bg-[#FAF8F4]'
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono text-[10px] uppercase">
                      <span className="font-bold">{f.type}</span>
                      <span>Conf {f.conf}</span>
                    </div>
                    <div className="mt-1 text-xs font-semibold text-[#141413]">{f.label}</div>
                    <div className="mt-0.5 font-mono text-xs text-[#141413]/80">{f.val}</div>
                  </button>
                ))}
              </div>

              {/* Pane 2: Obsidian Live Payload */}
              <div className="lg:col-span-5 bg-[#101216] text-stone-200 p-4 flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between pb-2.5 mb-3 border-b border-white/10 font-mono text-[11px] text-stone-400">
                    <span className="inline-flex items-center gap-1.5">
                      <Terminal className="h-3.5 w-3.5 text-emerald-400" />
                      {demo.codeTitle}
                    </span>
                    <span className="text-[10px] text-emerald-400">200 OK</span>
                  </div>
                  <pre className="font-mono text-[11px] leading-relaxed overflow-x-auto text-stone-300">
                    {demo.codeSnippet}
                  </pre>
                </div>
              </div>

              {/* Pane 3: Deterministic Routing Verdict */}
              <div className="lg:col-span-3 p-4 bg-[#FCFAF6] flex flex-col justify-between space-y-4">
                <div className="space-y-2.5">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/50 pb-1 border-b border-[#141413]/10">
                    Validation &amp; Routing Gates
                  </div>
                  {demo.checks.map((chk) => (
                    <div
                      key={chk.label}
                      className="p-2.5 rounded-lg border border-emerald-700/20 bg-emerald-50/70 space-y-1"
                    >
                      <div className="flex items-center justify-between font-mono text-[10px] font-bold text-emerald-800">
                        <span className="inline-flex items-center gap-1">
                          <CheckCircle2 className="h-3 w-3" />
                          {chk.status}
                        </span>
                      </div>
                      <p className="text-xs font-medium text-[#141413]">{chk.label}</p>
                    </div>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={onEnterConsole}
                  className="w-full h-9 rounded-lg bg-[#141413] hover:bg-[#2B2B28] text-[#F4F1EA] text-xs font-semibold inline-flex items-center justify-center gap-1.5"
                >
                  <span>Inspect in Real Console</span>
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 3: DARK ARCHITECTURAL ENGINE ARCHITECTURE */}
      <section id="architecture" className="py-20 bg-[#0D1015] text-[#F4F1EA] border-b border-white/10">
        <div className="max-w-[1440px] mx-auto px-5 sm:px-10 space-y-12">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-end">
            <div className="lg:col-span-7 space-y-3">
              <div className="font-mono text-[11px] uppercase tracking-widest text-stone-400">
                [03] DETERMINISTIC TRIAGE &amp; EXECUTION ENGINE
              </div>
              <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-white">
                Built for accuracy, auditability, and zero cloud token burn.
              </h2>
            </div>
            <p className="lg:col-span-5 text-sm text-stone-400 leading-relaxed">
              Every document routes through PyMuPDF structural triage first — extracting clean digital vector text instantly, while routing camera captures through OpenCV deskew, CLAHE, and PaddleOCR.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-px bg-white/10 border border-white/10 rounded-xl overflow-hidden">
            {[
              {
                code: 'TRIAGE // 01',
                title: 'Digital Vector PDFs',
                desc: 'Detects native text layers via PyMuPDF and extracts lines with 0.99 baseline confidence without running OCR.',
                formats: '.pdf (Vector)',
              },
              {
                code: 'TRIAGE // 02',
                title: 'Scanned & Camera Docs',
                desc: 'Runs OpenCV angle deskew, noise cleanup, and CLAHE contrast normalization before OCR recognition.',
                formats: '.pdf · .jpg · .png · .tiff · .webp',
              },
              {
                code: 'TRIAGE // 03',
                title: 'Lattice & Cluster Tables',
                desc: 'Reconstructs financial line items via pdfplumber grid lines and geometric coordinate row clustering.',
                formats: 'table_pdf · Multi-column',
              },
              {
                code: 'TRIAGE // 04',
                title: 'XY-Cut & Deterministic Rules',
                desc: 'Sorts reading order across columns, raycasts Key-Values, checks GSTIN Mod-36, and compiles Tally XML.',
                formats: '.xml · .md · .json',
              },
            ].map((card) => (
              <div key={card.code} className="bg-[#11151C] p-6 flex flex-col justify-between space-y-6">
                <div className="space-y-2.5">
                  <span className="font-mono text-[10px] tracking-widest text-amber-400">
                    {card.code}
                  </span>
                  <h3 className="font-display text-lg font-semibold text-white">{card.title}</h3>
                  <p className="text-xs text-stone-400 leading-relaxed">{card.desc}</p>
                </div>
                <div className="pt-3 border-t border-white/10 font-mono text-[11px] text-stone-300">
                  {card.formats}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* SECTION 4: TARGET BUSINESS VERTICALS */}
      <section id="verticals" className="py-20 bg-[#EAE4D8] border-b border-[#141413]/12">
        <div className="max-w-[1440px] mx-auto px-5 sm:px-10 space-y-10">
          <div className="max-w-2xl space-y-2">
            <div className="font-mono text-[11px] uppercase tracking-widest text-[#141413]/55">
              [04] TARGET INDUSTRIES &amp; WORKFLOWS
            </div>
            <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-[#141413]">
              Engineered for six core enterprise document workflows.
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
            {BUSINESS_VERTICALS.map((v) => (
              <div
                key={v.num}
                className="bg-[#F6F3EC] border border-[#141413]/12 rounded-xl p-6 space-y-4 hover:border-[#141413]/35 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-[#141413]/50">[{v.num}]</span>
                  <FileText className="h-4 w-4 text-[#141413]/40" />
                </div>
                <h3 className="font-display text-lg font-bold text-[#141413] leading-snug">
                  {v.name}
                </h3>
                <div className="space-y-2 pt-2 border-t border-[#141413]/10 text-xs text-[#141413]/75">
                  <p>
                    <strong className="font-mono text-[10px] uppercase tracking-wider block text-[#141413]/50">
                      Input Stream
                    </strong>
                    {v.input}
                  </p>
                  <p>
                    <strong className="font-mono text-[10px] uppercase tracking-wider block text-[#141413]/50">
                      DocuForge Action
                    </strong>
                    {v.output}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* SECTION 5: PRE-BOOKING & HONEST LAUNCH MATRIX */}
      <section id="prebook" className="py-20 bg-[#F6F3EC]">
        <div className="max-w-[1440px] mx-auto px-5 sm:px-10 grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
          {/* Left: Transparency & Cohort Details */}
          <div className="lg:col-span-6 space-y-8">
            <div className="space-y-3">
              <div className="font-mono text-[11px] uppercase tracking-widest text-[#141413]/55">
                [05] FOUNDING COHORT PRE-BOOKING
              </div>
              <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-[#141413]">
                Reserve your early-access deployment slot.
              </h2>
              <p className="text-sm text-[#141413]/75 leading-relaxed">
                Founding partners get direct onboarding with our core FastAPI appliance, custom invoice schema tuning, and priority access to upcoming multi-line Tally inventory &amp; GPU VLM features.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
              <div className="p-5 rounded-xl border border-[#141413]/12 bg-white space-y-2.5">
                <div className="flex items-center gap-1.5 font-mono text-[11px] font-bold text-emerald-800 uppercase">
                  <ShieldCheck className="h-4 w-4" />
                  <span>Live Today (Core v1.0)</span>
                </div>
                <ul className="space-y-1.5 text-[#141413]/75">
                  <li>• PDF &amp; Image ingestion + visual ROI inspection</li>
                  <li>• XY-Cut reading order &amp; Markdown compiler</li>
                  <li>• ISO 7064 Mod-36 GSTIN, PAN &amp; Math checks</li>
                  <li>• Tally Prime summary Purchase Voucher XML</li>
                </ul>
              </div>

              <div className="p-5 rounded-xl border border-[#141413]/12 bg-white space-y-2.5">
                <div className="flex items-center gap-1.5 font-mono text-[11px] font-bold text-amber-800 uppercase">
                  <Layers className="h-4 w-4" />
                  <span>Pilot Roadmap</span>
                </div>
                <ul className="space-y-1.5 text-[#141413]/75">
                  <li>• Full line-item Tally inventory XML mapping</li>
                  <li>• Multi-tenant API keys &amp; usage metering</li>
                  <li>• WhatsApp Bot / IMAP automated fetch</li>
                  <li>• GPU VLM fallback for cursive handwriting</li>
                </ul>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4 pt-2">
              <button
                type="button"
                onClick={onEnterConsole}
                className="h-10 px-5 rounded-full border border-[#141413]/25 bg-white hover:bg-[#EAE4D8] text-xs font-semibold inline-flex items-center gap-1.5 transition-colors"
              >
                <span>Open Interactive Workbench First</span>
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
              {stats && (
                <span className="inline-flex items-center gap-1.5 font-mono text-xs text-[#141413]/70">
                  <Clock className="h-3.5 w-3.5" />
                  {stats.total_prebookings} pilot requests logged on server
                </span>
              )}
            </div>
          </div>

          {/* Right: Live Persistent Booking Card */}
          <div className="lg:col-span-6 bg-white border border-[#141413]/15 rounded-2xl p-6 sm:p-8 shadow-[0_24px_60px_-24px_rgba(20,20,19,0.14)]">
            <h3 className="font-display text-xl font-bold text-[#141413]">
              Pre-Book Pilot Deployment
            </h3>
            <p className="text-xs text-[#141413]/65 mt-1">
              Submits live to <code className="font-mono">POST /v1/prebook</code> and returns a verified reservation reference ID.
            </p>

            <form onSubmit={handleSubmitPrebook} className="mt-5 space-y-4 text-xs">
              {confirmed && (
                <div className="p-4 rounded-xl border border-emerald-700/30 bg-emerald-50 text-emerald-950 space-y-1">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <CheckCircle2 className="h-4 w-4 text-emerald-700 shrink-0" />
                    <span>Pilot Slot Reserved · Queue #{confirmed.queue_position}</span>
                  </div>
                  <p className="font-mono text-[11px] font-bold">{confirmed.booking_id}</p>
                  <p>{confirmed.message}</p>
                </div>
              )}

              {error && (
                <div className="p-3 rounded-lg border border-red-700/30 bg-red-50 text-red-900">
                  {error}
                </div>
              )}

              <label className="block">
                <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                  Company / CA Firm Name *
                </span>
                <input
                  required
                  minLength={2}
                  type="text"
                  placeholder="e.g. Kongu Industrial Castings Pvt Ltd"
                  value={orgName}
                  onChange={(e) => setOrgName(e.target.value)}
                  className="mt-1 w-full h-10 px-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413] focus:outline-2 focus:outline-[#141413]"
                />
              </label>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="block">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                    Full Name *
                  </span>
                  <input
                    required
                    minLength={2}
                    type="text"
                    placeholder="Your name"
                    value={contactName}
                    onChange={(e) => setContactName(e.target.value)}
                    className="mt-1 w-full h-10 px-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413]"
                  />
                </label>

                <label className="block">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                    WhatsApp / Phone
                  </span>
                  <input
                    type="tel"
                    placeholder="+91 98XXXXXXXX"
                    value={phone}
                    onChange={(e) => setPhone(e.target.value)}
                    className="mt-1 w-full h-10 px-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413]"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="block">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                    Work Email *
                  </span>
                  <input
                    required
                    type="email"
                    placeholder="ops@company.in"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    className="mt-1 w-full h-10 px-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413]"
                  />
                </label>

                <label className="block">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                    Monthly Volume *
                  </span>
                  <select
                    value={volume}
                    onChange={(e) => setVolume(e.target.value)}
                    className="mt-1 w-full h-10 px-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413]"
                  >
                    <option value="Under 1,000 docs / month">Under 1,000 docs / mo</option>
                    <option value="1,000 - 10,000 docs / month">1,000 - 10,000 docs / mo</option>
                    <option value="10,000 - 50,000 docs / month">10,000 - 50,000 docs / mo</option>
                    <option value="50,000+ docs / month (On-Prem)">50,000+ docs (On-Prem)</option>
                  </select>
                </label>
              </div>

              <label className="block">
                <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                  Industry Vertical *
                </span>
                <select
                  value={vertical}
                  onChange={(e) => setVertical(e.target.value)}
                  className="mt-1 w-full h-10 px-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413]"
                >
                  {BUSINESS_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="font-mono text-[10px] uppercase tracking-wider text-[#141413]/65">
                  Document Workflow Details *
                </span>
                <textarea
                  required
                  rows={3}
                  placeholder="Describe your document formats and destination (Tally Prime XML, ERP JSON, RAG Markdown)..."
                  value={useCase}
                  onChange={(e) => setUseCase(e.target.value)}
                  className="mt-1 w-full p-3 rounded-lg border border-[#141413]/20 bg-[#FAF8F4] text-[#141413]"
                />
              </label>

              <button
                type="submit"
                disabled={busy}
                className="w-full h-11 rounded-full bg-[#141413] hover:bg-[#2B2B28] text-[#F4F1EA] text-xs font-semibold inline-flex items-center justify-center gap-2 transition-colors disabled:opacity-50"
              >
                <span>{busy ? 'Reserving Slot...' : 'Confirm Early-Access Pre-Booking'}</span>
                <Plus className="h-3.5 w-3.5" />
              </button>
            </form>
          </div>
        </div>
      </section>

      {/* Architectural Footer */}
      <footer className="border-t border-[#141413]/12 bg-[#EAE4D8] py-8 px-5 sm:px-10">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-4 font-mono text-[11px] uppercase tracking-wider text-[#141413]/60">
          <span>DOCUFORGE AI // ON-PREM DOCUMENT INFRASTRUCTURE</span>
          <button
            type="button"
            onClick={onEnterConsole}
            className="font-semibold text-[#141413] hover:underline inline-flex items-center gap-1"
          >
            <span>Enter Document Workbench</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </footer>
    </div>
  );
}
