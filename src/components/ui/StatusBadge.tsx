import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  MinusCircle,
  Clock,
} from 'lucide-react';

interface StatusBadgeProps {
  status: string;
  compact?: boolean;
}

export function StatusBadge({ status, compact = false }: StatusBadgeProps) {
  const norm = status.toUpperCase();

  let styles =
    'border-slate-200 bg-slate-100 text-slate-700 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300';
  let Icon = Clock;
  const label = status.replace(/_/g, ' ');

  if (
    norm === 'AUTO_APPROVED' ||
    norm === 'RESOLVED' ||
    norm === 'SAME' ||
    norm === 'VERIFIED' ||
    norm === 'ALL_DETAILS_MATCH' ||
    norm === 'PASSED' ||
    norm === 'PASS' ||
    norm === 'CLOSED' ||
    norm === 'COMPLETED'
  ) {
    styles =
      'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900/60 dark:bg-emerald-950/50 dark:text-emerald-300';
    Icon = CheckCircle2;
  } else if (
    norm === 'HITL_REVIEW_REQUIRED' ||
    norm === 'MAP_TO_MANUAL_REVIEW' ||
    norm === 'PENDING' ||
    norm === 'DIFFERS' ||
    norm === 'VARIANCE_DETECTED' ||
    norm === 'FLAGGED_FOR_AUDIT' ||
    norm === 'FLAGGED'
  ) {
    styles =
      'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/50 dark:text-amber-300';
    Icon = AlertTriangle;
  } else if (
    norm === 'REJECTED' ||
    norm === 'FRAUD_FLAG_REJECTED' ||
    norm === 'FAILED' ||
    norm === 'FAIL' ||
    norm === 'OPEN' ||
    norm === 'REJECTED_KYC_INCOMPLETE'
  ) {
    styles =
      'border-red-200 bg-red-50 text-red-800 dark:border-red-900/60 dark:bg-red-950/50 dark:text-red-300';
    Icon = XCircle;
  } else if (norm === 'NOT_AVAILABLE_ON_PROOF' || norm === 'NOT_APPLICABLE_SINGLE_PAGE') {
    styles =
      'border-slate-200 bg-stone-100 text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400';
    Icon = MinusCircle;
  }

  return (
    <span
      className={`inline-flex items-center gap-1.5 border font-mono uppercase tracking-wider whitespace-nowrap ${
        compact ? 'px-1.5 py-0.5 text-[10px] rounded' : 'px-2 py-0.5 text-[11px] rounded-md'
      } font-medium ${styles}`}
    >
      <Icon className={compact ? 'h-3 w-3 shrink-0' : 'h-3.5 w-3.5 shrink-0'} />
      <span>{label}</span>
    </span>
  );
}
