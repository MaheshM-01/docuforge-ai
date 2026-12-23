export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  ocr_engine: string;
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  width: number;
  height: number;
}

export interface OCRLine {
  text: string;
  confidence: number;
  bbox: BoundingBox;
  polygon: number[][];
  page: number;
  line_index: number;
  origin: string;
  reading_order_idx: number;
}

export interface PageResult {
  page_number: number;
  width: number;
  height: number;
  line_count: number;
  avg_confidence: number;
  lines: OCRLine[];
  full_text: string;
  reading_order_text: string;
}

export interface TableData {
  page: number;
  table_index: number;
  bbox: BoundingBox;
  rows: number;
  cols: number;
  headers: string[];
  data: string[][];
  confidence: number;
  extraction_method: string;
  markdown: string;
}

export interface ExtractedEntity {
  entity_type: string;
  value: string;
  normalized: string;
  confidence: number;
  source_text: string;
  page: number;
  bbox: BoundingBox;
  validation_status: string | null;
  validation_error: string | null;
}

export interface KeyValueAssociation {
  label_text: string;
  value_text: string;
  label_bbox: BoundingBox;
  value_bbox: BoundingBox;
  page: number;
  confidence: number;
  geometric_relation: string;
}

export interface DocumentTriage {
  doc_type: string;
  page_count: number;
  has_text_layer: boolean;
  has_raster_images: boolean;
  has_vector_lines: boolean;
  character_density: number;
  needs_ocr: boolean;
  confidence: number;
}

export interface PipelineResponse {
  success: boolean;
  filename: string;
  doc_type: string;
  page_count: number;
  quality_score: number;
  processing_time_ms: number;
  confidence_distribution: Record<string, number>;
  triage: DocumentTriage;
  pages: PageResult[];
  entities: ExtractedEntity[];
  tables: TableData[];
  key_values: KeyValueAssociation[];
  universal_markdown: string;
  pipeline_steps: string[];
  warnings: string[];
}

export interface ValidationRequest {
  gstin?: string;
  pan?: string;
  subtotal?: number;
  tax_amount?: number;
  total_amount?: number;
}

export interface ValidationResponse {
  is_valid: boolean;
  field_results: Record<
    string,
    {
      value: string;
      is_valid: boolean;
      reason: string | null;
    }
  >;
  mathematical_balance: {
    subtotal: number;
    tax_amount: number;
    computed_total: number;
    provided_total: number;
    discrepancy: number;
    is_balanced: boolean;
  } | null;
}

export interface ProcessedDocumentSession {
  id: string;
  file: File;
  pipeline: PipelineResponse;
  pagePreviewUrls: Record<number, string>;
  validation: ValidationResponse | null;
  createdAt: string;
}

export interface PreBookPayload {
  organization_name: string;
  contact_name: string;
  contact_email: string;
  phone?: string;
  business_vertical: string;
  monthly_document_volume: string;
  primary_use_case: string;
}

export interface PreBookResponse {
  booking_id: string;
  status: string;
  submitted_at: string;
  queue_position: number;
  message: string;
}

export interface PreBookStats {
  total_prebookings: number;
  recent_verticals: string[];
}
