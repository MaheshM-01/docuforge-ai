"""initial_kyc_schema

Revision ID: 945a8b3b5b33
Revises: 
Create Date: 2026-11-14 11:55:45.343268+00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '945a8b3b5b33'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. caf_records (Master Table)
    op.create_table(
        'caf_records',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('serial_barcode', sa.String(length=64), nullable=False),
        sa.Column('form_type', sa.String(length=128), nullable=False),
        sa.Column('form_version', sa.String(length=128), nullable=False),
        sa.Column('decision', sa.String(length=32), nullable=False),
        sa.Column('overall_confidence', sa.Float(), nullable=False),
        sa.Column('threshold_used', sa.Float(), nullable=False, server_default='0.85'),
        sa.Column('processing_time_ms', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('image_path', sa.String(length=512), nullable=True),
        sa.Column('raw_json', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
    )
    op.create_index('ix_caf_records_serial_barcode', 'caf_records', ['serial_barcode'])
    op.create_index('ix_caf_records_decision', 'caf_records', ['decision'])
    op.create_index('ix_caf_records_created_at', 'caf_records', ['created_at'])
    op.create_index('idx_caf_decision_created', 'caf_records', ['decision', 'created_at'])
    op.create_index('idx_caf_barcode_created', 'caf_records', ['serial_barcode', 'created_at'])

    # 2. telecom_identifiers
    op.create_table(
        'telecom_identifiers',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('serial_barcode', sa.String(length=64), nullable=False),
        sa.Column('existing_barcode_or_account', sa.String(length=64), nullable=True),
        sa.Column('aadhaar_number', sa.String(length=16), nullable=False),
        sa.Column('allocated_mobile_number', sa.String(length=16), nullable=False),
        sa.Column('sim_iccid', sa.String(length=32), nullable=False),
        sa.Column('subscriber_status', sa.String(length=32), nullable=False, server_default='Individual'),
    )
    op.create_index('ix_telecom_identifiers_record_id', 'telecom_identifiers', ['record_id'], unique=True)
    op.create_index('ix_telecom_identifiers_serial_barcode', 'telecom_identifiers', ['serial_barcode'])
    op.create_index('ix_telecom_identifiers_aadhaar_number', 'telecom_identifiers', ['aadhaar_number'])
    op.create_index('ix_telecom_identifiers_allocated_mobile_number', 'telecom_identifiers', ['allocated_mobile_number'])
    op.create_index('ix_telecom_identifiers_sim_iccid', 'telecom_identifiers', ['sim_iccid'])

    # 3. subscriber_personal
    op.create_table(
        'subscriber_personal',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('first_name', sa.String(length=64), nullable=False),
        sa.Column('middle_name', sa.String(length=64), nullable=True),
        sa.Column('last_name', sa.String(length=64), nullable=False),
        sa.Column('full_name', sa.String(length=128), nullable=False),
        sa.Column('father_or_husband_name', sa.String(length=128), nullable=False),
        sa.Column('nationality', sa.String(length=32), nullable=False, server_default='INDIAN'),
        sa.Column('gender', sa.String(length=16), nullable=False, server_default='Male'),
        sa.Column('dob', sa.String(length=16), nullable=False),
        sa.Column('age', sa.Integer(), nullable=True),
    )
    op.create_index('ix_subscriber_personal_record_id', 'subscriber_personal', ['record_id'], unique=True)
    op.create_index('ix_subscriber_personal_full_name', 'subscriber_personal', ['full_name'])

    # 4. address_details
    op.create_table(
        'address_details',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('house_or_flat', sa.String(length=128), nullable=False),
        sa.Column('street_or_village', sa.String(length=256), nullable=False),
        sa.Column('locality_or_tehsil', sa.String(length=256), nullable=False),
        sa.Column('city_or_district', sa.String(length=128), nullable=False),
        sa.Column('state', sa.String(length=64), nullable=False),
        sa.Column('pin_code', sa.String(length=16), nullable=False),
        sa.Column('alternate_contact_no', sa.String(length=32), nullable=True),
    )
    op.create_index('ix_address_details_record_id', 'address_details', ['record_id'], unique=True)
    op.create_index('ix_address_details_pin_code', 'address_details', ['pin_code'])

    # 5. identity_proofs
    op.create_table(
        'identity_proofs',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('photo_id_type', sa.String(length=64), nullable=False, server_default='AADHAAR CARD'),
        sa.Column('photo_id_number', sa.String(length=32), nullable=False),
        sa.Column('photo_id_issue_date', sa.String(length=16), nullable=True),
        sa.Column('photo_id_place', sa.String(length=64), nullable=True),
        sa.Column('photo_id_authority', sa.String(length=64), nullable=True, server_default='UID'),
        sa.Column('address_proof_type', sa.String(length=64), nullable=False, server_default='AADHAAR CARD'),
        sa.Column('address_proof_number', sa.String(length=32), nullable=False),
        sa.Column('address_proof_issue_date', sa.String(length=16), nullable=True),
        sa.Column('address_proof_authority', sa.String(length=64), nullable=True, server_default='UID'),
    )
    op.create_index('ix_identity_proofs_record_id', 'identity_proofs', ['record_id'], unique=True)

    # 6. visual_evidence
    op.create_table(
        'visual_evidence',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('customer_photo_path', sa.String(length=512), nullable=True),
        sa.Column('customer_signature_path', sa.String(length=512), nullable=True),
        sa.Column('retailer_stamp_path', sa.String(length=512), nullable=True),
        sa.Column('employee_stamp_path', sa.String(length=512), nullable=True),
    )
    op.create_index('ix_visual_evidence_record_id', 'visual_evidence', ['record_id'], unique=True)

    # 7. audit_verifications
    op.create_table(
        'audit_verifications',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('aadhaar_cross_match', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('aadhaar_checksum_valid', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('sim_iccid_valid', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('mobile_number_valid', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('pin_code_valid', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('customer_photo_detected', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('customer_signature_detected', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('retailer_stamp_detected', sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column('audit_flags', sa.Text(), nullable=False, server_default='[]'),
    )
    op.create_index('ix_audit_verifications_record_id', 'audit_verifications', ['record_id'], unique=True)

    # 8. nlp_intelligence_reports
    op.create_table(
        'nlp_intelligence_reports',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('name_signature_consistency_score', sa.Float(), nullable=False, server_default='1.0'),
        sa.Column('name_signature_match_verdict', sa.String(length=64), nullable=False, server_default='STRONG_MATCH'),
        sa.Column('phonetic_location_canonical', sa.String(length=128), nullable=False, server_default='VISAKHAPATNAM'),
        sa.Column('address_parsed_components', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('detected_scripts', sa.Text(), nullable=False, server_default='[]'),
        sa.Column('named_entities_tagged', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('phonetic_matching_analysis', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('cross_entity_consistency', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('script_coverage_breakdown', sa.Text(), nullable=False, server_default='{}'),
    )
    op.create_index('ix_nlp_intelligence_reports_record_id', 'nlp_intelligence_reports', ['record_id'], unique=True)

    # 9. manual_review_items (HITL Queue)
    op.create_table(
        'manual_review_items',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('record_id', sa.String(length=36), sa.ForeignKey('caf_records.id', ondelete='CASCADE'), nullable=False),
        sa.Column('field_name', sa.String(length=64), nullable=False),
        sa.Column('extracted_value', sa.String(length=256), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('threshold', sa.Float(), nullable=False, server_default='0.85'),
        sa.Column('status', sa.String(length=32), nullable=False, server_default='FLAGGED_MANUAL_REVIEW'),
        sa.Column('bounding_box', sa.Text(), nullable=True),
        sa.Column('crop_image_path', sa.String(length=512), nullable=True),
        sa.Column('reason', sa.String(length=512), nullable=False),
        sa.Column('suggested_correction', sa.String(length=256), nullable=True),
        sa.Column('resolved_value', sa.String(length=256), nullable=True),
        sa.Column('resolved_by', sa.String(length=64), nullable=True),
        sa.Column('resolved_at', sa.DateTime(), nullable=True),
        sa.Column('reviewer_notes', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
    )
    op.create_index('ix_manual_review_items_record_id', 'manual_review_items', ['record_id'])
    op.create_index('ix_manual_review_items_field_name', 'manual_review_items', ['field_name'])
    op.create_index('ix_manual_review_items_status', 'manual_review_items', ['status'])
    op.create_index('ix_manual_review_items_created_at', 'manual_review_items', ['created_at'])
    op.create_index('idx_review_status_field', 'manual_review_items', ['status', 'field_name'])

    # 10. batch_jobs
    op.create_table(
        'batch_jobs',
        sa.Column('batch_id', sa.String(length=64), primary_key=True),
        sa.Column('name', sa.String(length=128), nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False, server_default='PENDING'),
        sa.Column('total_files', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('processed_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('auto_approved_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('manual_review_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('failed_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('throughput_docs_per_sec', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.Column('config_params', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('error_summary', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('created_at', sa.DateTime(), nullable=False),
    )
    op.create_index('ix_batch_jobs_status', 'batch_jobs', ['status'])
    op.create_index('ix_batch_jobs_created_at', 'batch_jobs', ['created_at'])

    # 11. system_audit_logs
    op.create_table(
        'system_audit_logs',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('action', sa.String(length=64), nullable=False),
        sa.Column('entity_type', sa.String(length=64), nullable=False),
        sa.Column('entity_id', sa.String(length=64), nullable=False),
        sa.Column('actor', sa.String(length=64), nullable=False, server_default='SYSTEM'),
        sa.Column('details', sa.Text(), nullable=False, server_default='{}'),
        sa.Column('created_at', sa.DateTime(), nullable=False),
    )
    op.create_index('ix_system_audit_logs_action', 'system_audit_logs', ['action'])
    op.create_index('ix_system_audit_logs_entity_type', 'system_audit_logs', ['entity_type'])
    op.create_index('ix_system_audit_logs_entity_id', 'system_audit_logs', ['entity_id'])
    op.create_index('ix_system_audit_logs_created_at', 'system_audit_logs', ['created_at'])


def downgrade() -> None:
    op.drop_table('system_audit_logs')
    op.drop_table('batch_jobs')
    op.drop_table('manual_review_items')
    op.drop_table('nlp_intelligence_reports')
    op.drop_table('audit_verifications')
    op.drop_table('visual_evidence')
    op.drop_table('identity_proofs')
    op.drop_table('address_details')
    op.drop_table('subscriber_personal')
    op.drop_table('telecom_identifiers')
    op.drop_table('caf_records')
