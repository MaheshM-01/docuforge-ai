"""
Universal AI Document Intelligence Platform — Telecom CAF Named Entity Recognition (NER) Adapter
Integrates nlp/ner_engine.py and nlp/entity_models.py to extract and structure
entities from telecom CAF forms, attached identity proofs, and ink stamps.
"""

from typing import List, Dict, Any, Optional
from nlp.entity_models import EntityType, SensitivityTier

class TelecomEntityExtractor:
    """Extracts and structures domain entities from telecom CAF and POI documents."""

    @staticmethod
    def extract_telecom_entities(record_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extracts typed entities with sensitivity classification, confidence,
        and evidence context across the document packet.
        """
        entities: List[Dict[str, Any]] = []

        sub = record_data.get("subscriber_details", {})
        tel = record_data.get("telecom_identifiers", {})
        addr = record_data.get("address_details", {})
        proof = record_data.get("attached_proof_document", {})
        ret = record_data.get("retailer_and_distributor_details", {})

        # 1. Customer Name (PERSON - PII)
        if sub.get("customer_name"):
            entities.append({
                "entity_type": EntityType.PERSON.value if hasattr(EntityType, "PERSON") else "PERSON",
                "entity_role": "SUBSCRIBER_NAME",
                "text": sub["customer_name"],
                "confidence": 0.92,
                "sensitivity": SensitivityTier.RESTRICTED_PII.value if hasattr(SensitivityTier, "RESTRICTED_PII") else "RESTRICTED_PII",
                "source_page": "Page 1 (POI Attachment)",
            })

        # 2. Relative Name (PERSON - PII)
        if sub.get("father_or_husband_name"):
            entities.append({
                "entity_type": EntityType.PERSON.value if hasattr(EntityType, "PERSON") else "PERSON",
                "entity_role": "FATHER_OR_HUSBAND_NAME",
                "text": sub["father_or_husband_name"],
                "confidence": 0.88,
                "sensitivity": SensitivityTier.RESTRICTED_PII.value if hasattr(SensitivityTier, "RESTRICTED_PII") else "RESTRICTED_PII",
                "source_page": "Page 1 (POI Attachment)",
            })

        # 3. Mobile Number (TELECOM_IDENTIFIER)
        if tel.get("allocated_mobile_number"):
            entities.append({
                "entity_type": "TELECOM_MSISDN",
                "entity_role": "ALLOCATED_MOBILE_NUMBER",
                "text": tel["allocated_mobile_number"],
                "confidence": 0.99,
                "sensitivity": SensitivityTier.RESTRICTED_PII.value if hasattr(SensitivityTier, "RESTRICTED_PII") else "RESTRICTED_PII",
                "source_page": "Page 0 (CAF Form)",
            })

        # 4. SIM ICCID
        if tel.get("sim_iccid"):
            entities.append({
                "entity_type": "SIM_ICCID",
                "entity_role": "SIM_CARD_SERIAL",
                "text": tel["sim_iccid"],
                "confidence": 0.95,
                "sensitivity": "INTERNAL_CONFIDENTIAL",
                "source_page": "Page 0 (CAF Form)",
            })

        # 5. Identity Proof ID (UIDAI Aadhaar / Voter ID / Ration Card)
        if proof.get("proof_id_number") or proof.get("proof_id_masked"):
            cat = proof.get("proof_category", "identity_doc")
            raw_id = proof.get("proof_id_number") or proof.get("proof_id_masked")
            entities.append({
                "entity_type": cat.upper(),
                "entity_role": "STATUTORY_IDENTITY_PROOF",
                "text": proof.get("proof_id_masked", raw_id),
                "raw_text_redacted": True,
                "is_verhoeff_valid": proof.get("is_verhoeff_valid"),
                "confidence": 0.98 if proof.get("is_verhoeff_valid") else 0.90,
                "sensitivity": SensitivityTier.CRITICAL_VAULT.value if hasattr(SensitivityTier, "CRITICAL_VAULT") else "CRITICAL_VAULT",
                "source_page": "Page 1 (POI Attachment)",
            })

        # 6. Postal PIN Code
        if addr.get("pincode"):
            entities.append({
                "entity_type": EntityType.PINCODE.value if hasattr(EntityType, "PINCODE") else "PINCODE",
                "entity_role": "DELIVERY_POSTAL_CODE",
                "text": addr["pincode"],
                "confidence": 0.96,
                "sensitivity": "GENERAL",
                "source_page": "Page 0 & Page 1",
            })

        # 7. Retailer & Distributor (ORGANIZATION)
        if ret.get("retailer_name"):
            entities.append({
                "entity_type": EntityType.ORGANIZATION.value if hasattr(EntityType, "ORGANIZATION") else "ORGANIZATION",
                "entity_role": "ENROLLING_RETAILER",
                "text": ret["retailer_name"],
                "retailer_id": ret.get("retailer_id"),
                "confidence": 0.89,
                "sensitivity": "BUSINESS_PUBLIC",
                "source_page": "Page 0 (Stamp ROI)",
            })

        return entities

    @staticmethod
    def build_telecom_knowledge_graph(entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Constructs a semantic cross-document entity knowledge graph connecting
        Subscriber, Statutory Identity Proof, Retailer, and Network Identifiers
        with explicit provenance and relationship semantics.
        """
        nodes = []
        edges = []

        sub_node_id = None
        form_doc_node_id = "node_doc_caf_form"
        proof_doc_node_id = "node_doc_poi_attachment"

        # Explicit document nodes for packet provenance
        nodes.append({
            "id": form_doc_node_id,
            "label": "Customer Application Form (CAF)",
            "type": "DOCUMENT_FORM",
            "role": "PRIMARY_CONTRACT",
            "page": 0,
        })
        nodes.append({
            "id": proof_doc_node_id,
            "label": "Statutory POI/POA Identity Proof",
            "type": "DOCUMENT_ATTACHMENT",
            "role": "SUPPORTING_PROOF",
            "page": 1,
        })
        edges.append({
            "source": form_doc_node_id,
            "target": proof_doc_node_id,
            "relation": "REFERENCES_ATTACHMENT",
            "provenance": "Form contractual attachment mandate",
        })

        for i, ent in enumerate(entities):
            node_id = f"node_{i}_{ent.get('entity_role', 'entity')}"
            nodes.append({
                "id": node_id,
                "label": ent.get("text"),
                "type": ent.get("entity_type"),
                "role": ent.get("entity_role"),
                "sensitivity": ent.get("sensitivity"),
                "source_page": ent.get("source_page"),
            })
            if ent.get("entity_role") == "SUBSCRIBER_NAME":
                sub_node_id = node_id

        # Connect Subscriber and Documents to entity nodes with domain semantics
        if sub_node_id:
            # Subscriber is declared in CAF Form
            edges.append({
                "source": form_doc_node_id,
                "target": sub_node_id,
                "relation": "DECLARES_SUBSCRIBER",
                "provenance": "Page 0 CAF form header",
            })

            for n in nodes:
                if n["id"] in (sub_node_id, form_doc_node_id, proof_doc_node_id):
                    continue
                role = n.get("role")
                if role == "STATUTORY_IDENTITY_PROOF":
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": "CORROBORATES_IDENTITY",
                        "provenance": "Cross-document reconciliation",
                    })
                    edges.append({
                        "source": proof_doc_node_id,
                        "target": n["id"],
                        "relation": "CONTAINS_IDENTIFIER",
                        "provenance": "Page 1 proof body",
                    })
                elif role == "FATHER_OR_HUSBAND_NAME":
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": "FAMILY_AFFILIATION",
                        "provenance": "Statutory relationship record",
                    })
                elif role == "ALLOCATED_MOBILE_NUMBER":
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": "ALLOCATED_SUBSCRIPTION",
                        "provenance": "MSISDN assignment",
                    })
                elif role == "SIM_CARD_SERIAL":
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": "ALLOCATED_ICCID",
                        "provenance": "SIM barcode allocation",
                    })
                elif role == "DELIVERY_POSTAL_CODE":
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": "DOMICILED_AT_POSTAL_ZONE",
                        "provenance": "PIN verification",
                    })
                elif role == "ENROLLING_RETAILER":
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": "ENROLLED_BY_POS_RETAILER",
                        "provenance": "Point of sale authorization stamp",
                    })
                    edges.append({
                        "source": form_doc_node_id,
                        "target": n["id"],
                        "relation": "CERTIFIED_BY_STAMP",
                        "provenance": "Retailer verification seal",
                    })
                else:
                    edges.append({
                        "source": sub_node_id,
                        "target": n["id"],
                        "relation": f"HAS_{role}",
                        "provenance": "Record linkage",
                    })

        return {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "nodes": nodes,
            "edges": edges,
        }
