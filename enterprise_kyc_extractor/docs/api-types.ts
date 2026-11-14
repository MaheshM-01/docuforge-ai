/**
 * =============================================================================
 * DOCUFORGE AI — FRONTEND TYPESCRIPT TYPE DEFINITIONS (PRODUCTION SDK)
 * =============================================================================
 * Auto-compatible with Next.js 14, React 18/19, Vue 3, SvelteKit, and Angular.
 * Generated from OpenAPI 3.1 & Pydantic v2 schemas.
 * =============================================================================
 */

export type DecisionStatus = "AUTO_APPROVED" | "MAP_TO_MANUAL_REVIEW" | "REJECTED";
export type FieldStatus = "VERIFIED" | "FLAGGED_MANUAL_REVIEW" | "AUTO_CORRECTED" | "REJECTED";
export type EscalationLevel = "NONE" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL_FRAUD_RISK";
export type Gender = "Male" | "Female" | "Transgender";
export type SubscriberStatus = "Individual" | "Bulk" | "Corporate" | "Foreigner" | "Outstation";
export type EvidenceType = "photo" | "signature" | "retailer_stamp" | "employee_stamp";

export interface BoundingBox {
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
}

export interface FieldExtraction {
  field_name: string;
  value: any;
  confidence: number;
  threshold: number;
  status: FieldStatus;
  nlp_entity_type?: string | null;
  bounding_box?: BoundingBox | null;
  review_reason?: string | null;
}

export interface TelecomIdentifiers {
  serial_barcode: string;
  existing_barcode_or_account?: string | null;
  aadhaar_number: string;
  allocated_mobile_number: string;
  sim_iccid: string;
  subscriber_status?: SubscriberStatus;
}

export interface SubscriberPersonalDetails {
  first_name: string;
  middle_name?: string | null;
  last_name: string;
  full_name: string;
  father_or_husband_name: string;
  nationality: string;
  gender: Gender;
  dob: string;
  age?: number | null;
}

export interface AddressDetails {
  house_or_flat: string;
  street_or_village: string;
  locality_or_tehsil: string;
  city_or_district: string;
  state: string;
  pin_code: string;
  alternate_contact_no?: string | null;
}

export interface IdentityAndAddressProof {
  photo_id_type: string;
  photo_id_number: string;
  photo_id_issue_date?: string | null;
  photo_id_place?: string | null;
  photo_id_authority?: string | null;
  address_proof_type: string;
  address_proof_number: string;
  address_proof_issue_date?: string | null;
  address_proof_authority?: string | null;
}

export interface VisualEvidence {
  customer_photo_path?: string | null;
  customer_signature_path?: string | null;
  retailer_stamp_path?: string | null;
  employee_stamp_path?: string | null;
}

export interface AuditVerification {
  aadhaar_cross_match: boolean;
  aadhaar_checksum_valid: boolean;
  sim_iccid_valid: boolean;
  mobile_number_valid: boolean;
  pin_code_valid: boolean;
  customer_photo_detected: boolean;
  customer_signature_detected: boolean;
  retailer_stamp_detected: boolean;
  audit_flags: string[];
}

export interface ManualReviewItem {
  id?: string;
  record_id?: string;
  serial_barcode?: string;
  field_name: string;
  extracted_value: any;
  confidence: number;
  threshold: number;
  status: FieldStatus;
  bounding_box?: BoundingBox | null;
  crop_image_path?: string | null;
  crop_image_url?: string | null;
  reason: string;
  suggested_correction?: string | null;
  resolved_value?: string | null;
  resolved_by?: string | null;
  resolved_at?: string | null;
  reviewer_notes?: string | null;
  created_at?: string;
}

export interface ManualReviewQueue {
  requires_human_review: boolean;
  escalation_level: EscalationLevel;
  total_flagged_fields: number;
  items_to_review: ManualReviewItem[];
  reviewer_instructions: string;
}

export interface NLPIntelligenceReport {
  name_signature_consistency_score: number;
  name_signature_match_verdict: string;
  address_parsed_components: Record<string, string>;
  detected_scripts: string[];
  phonetic_location_canonical: string;
  named_entities_tagged?: Record<string, string[]> | null;
  phonetic_matching_analysis?: Record<string, any> | null;
  cross_entity_consistency?: Record<string, any> | null;
  script_coverage_breakdown?: Record<string, number> | null;
}

export interface AirtelCAFRecord {
  id?: string;
  form_type: string;
  form_version: string;
  decision: DecisionStatus;
  overall_confidence: number;
  threshold_used: number;
  manual_review_queue: ManualReviewQueue;
  nlp_intelligence: NLPIntelligenceReport;
  fields: Record<string, FieldExtraction>;
  identifiers: TelecomIdentifiers;
  subscriber: SubscriberPersonalDetails;
  address: AddressDetails;
  poi_poa: IdentityAndAddressProof;
  evidence: VisualEvidence;
  audit: AuditVerification;
  extraction_timestamp: string;
  processing_time_ms: number;
}

// -----------------------------------------------------------------------------
// API Response Wrappers
// -----------------------------------------------------------------------------

export interface CAFRecordSummaryItem {
  id: string;
  serial_barcode: string;
  full_name: string;
  allocated_mobile_number: string;
  aadhaar_number: string;
  decision: DecisionStatus;
  overall_confidence: number;
  flagged_fields_count: number;
  processing_time_ms: number;
  created_at: string;
}

export interface CAFRecordListResponse {
  items: CAFRecordSummaryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ManualReviewQueueResponse {
  items: ManualReviewItem[];
  total_pending: number;
  page: number;
  page_size: number;
}

export interface ReviewActionRequest {
  resolved_value: string;
  resolved_by: string;
  status?: FieldStatus;
  notes?: string;
}

export interface ReviewActionResponse {
  success: boolean;
  item_id: string;
  resolved_value: string;
  parent_record_id: string;
  parent_record_decision: DecisionStatus;
  remaining_pending_items_for_record: number;
  message: string;
}

export interface BatchJobResponse {
  batch_id: string;
  name: string;
  status: "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
  total_files: number;
  processed_count: number;
  auto_approved_count: number;
  manual_review_count: number;
  failed_count: number;
  throughput_docs_per_sec: number;
  progress_percent: number;
  estimated_remaining_seconds?: number | null;
  started_at: string;
  completed_at?: string | null;
}

export interface AnalyticsDashboardResponse {
  total_documents_processed: number;
  auto_approved_count: number;
  manual_review_records_count: number;
  rejected_count: number;
  pending_review_fields_count: number;
  auto_approval_rate_percent: number;
  average_latency_ms: number;
  daily_target_sla: number;
  system_health: "OPTIMAL" | "DEGRADED" | "CRITICAL";
  accuracy_matrix?: {
    overall_accuracy_percent: number;
    dataset_fields_evaluated: number;
    character_error_rate_cer: number;
  } | null;
}

export interface RegulatoryComplianceResponse {
  serial_barcode: string;
  overall_compliance: "PASSED" | "FLAGGED_FOR_AUDIT";
  evaluated_at: string;
  uidai_auth: {
    source: string;
    auth_status: "MATCH" | "MISMATCH";
    aadhaar_checksum_valid: boolean;
    pin_code_valid: boolean;
    match_score: number;
    transaction_id: string;
    message: string;
  };
  dot_tafcop: {
    source: string;
    active_connections_count: number;
    dot_max_allowed: number;
    exceeds_dot_limit: boolean;
    fraud_risk_score: "LOW" | "MEDIUM" | "HIGH";
    compliance_verdict: string;
    message: string;
  };
  india_post: {
    source: string;
    pincode: string;
    is_valid: boolean;
    district: string;
    state: string;
    office_name: string;
  };
  can_auto_activate: boolean;
}

export interface SIMActivationResponse {
  source: string;
  provisioning_status: "ACTIVATED" | "REJECTED_KYC_INCOMPLETE";
  activation_id?: string;
  msisdn?: string;
  iccid?: string;
  network_circle?: string;
  plan_profile?: string;
  hlr_routing_code?: string;
  message: string;
}

export interface IntegrationsHealthResponse {
  status: "operational" | "degraded";
  gateways: Record<string, {
    service_name: string;
    state: "CLOSED" | "OPEN" | "HALF_OPEN";
    failure_count: number;
    failure_threshold: number;
    recovery_timeout_sec: number;
    cooldown_remaining_sec: number;
    total_successes: number;
  }>;
}
