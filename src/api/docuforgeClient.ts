import type {
  DocumentTriage,
  HealthResponse,
  PipelineResponse,
  PreBookPayload,
  PreBookResponse,
  PreBookStats,
  ValidationRequest,
  ValidationResponse,
} from '../types/docuforge';

const BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
export const CORE_V1 = `${BASE_URL}/v1`;

export class ApiError extends Error {
  status: number;
  detail: string;
  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status} ${res.statusText}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || errBody.message || detail;
    } catch {
      // keep HTTP error message
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthResponse> {
  return fetchJson(`${BASE_URL}/health`);
}

export async function classifyDocument(file: File): Promise<DocumentTriage> {
  const form = new FormData();
  form.append('file', file);
  return fetchJson(`${CORE_V1}/classify`, { method: 'POST', body: form });
}

export async function processOcrPipeline(file: File): Promise<PipelineResponse> {
  const form = new FormData();
  form.append('file', file);
  return fetchJson(`${CORE_V1}/ocr`, { method: 'POST', body: form });
}

export async function renderPagePreviewUrl(file: File, page: number): Promise<string> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${CORE_V1}/preview?page=${page}`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new ApiError(res.status, `Preview render failed for page ${page}`);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function validateDocumentRules(
  payload: ValidationRequest
): Promise<ValidationResponse> {
  return fetchJson(`${CORE_V1}/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function exportDocumentContent(
  file: File,
  format: 'markdown' | 'tally_xml' | 'json'
): Promise<string> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${CORE_V1}/export?format=${format}`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new ApiError(res.status, `Export failed (${res.status})`);
  }
  return res.text();
}

export async function submitPilotPrebooking(
  payload: PreBookPayload
): Promise<PreBookResponse> {
  return fetchJson(`${CORE_V1}/prebook`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function getPrebookStats(): Promise<PreBookStats> {
  return fetchJson(`${CORE_V1}/prebook/stats`);
}
