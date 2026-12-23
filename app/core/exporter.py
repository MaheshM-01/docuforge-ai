"""
DocuForge AI - Universal Document Exporter Subsystem
Produces OXR-style Markdown, hierarchical JSON, and India-compliant Tally XML (e-Invoice format).
"""

from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom
from typing import Dict, Any, List

from app.models.document import PipelineResult, ExtractedEntity, KeyValueAssociation, TableData


class UniversalDocumentExporter:
    @classmethod
    def to_markdown(cls, result: PipelineResult) -> str:
        """Generates SOTA Universal Document Markdown (OXR/Docling compatible)."""
        md: List[str] = []
        md.append(f"# {result.filename}\n")
        md.append(f"**Document Type:** `{result.doc_type}` | **Pages:** `{result.page_count}` | **Quality Score:** `{result.quality_score:.1%}`\n")
        md.append("---\n")

        # 1. Extracted Key Entities
        if result.entities:
            md.append("## 🔑 Extracted Business Entities\n")
            md.append("| Entity Type | Extracted Value | Confidence | Page |")
            md.append("|---|---|---|---|")
            for ent in result.entities:
                status_icon = "✅" if ent.validation_status == "valid" else "⚠️"
                md.append(f"| **{ent.entity_type.upper()}** | `{ent.normalized}` {status_icon} | {ent.confidence:.1%} | P.{ent.page} |")
            md.append("\n")

        # 2. Key-Value Associations (2D Raycasted)
        if result.key_values:
            md.append("## 📌 Key-Value Mappings\n")
            for kv in result.key_values:
                md.append(f"- **{kv.label_text}:** `{kv.value_text}` _(conf: {kv.confidence:.0%})_")
            md.append("\n")

        # 3. Tabular Data (Rendered as GFM Tables)
        if result.tables:
            md.append("## 📊 Structured Tables\n")
            for t in result.tables:
                md.append(f"### Table {t.table_index + 1} (Page {t.page})\n")
                md.append(t.to_markdown())
                md.append("\n")

        # 4. Reading-Ordered Text Stream
        md.append("## 📖 Flow Text (Topological Reading Order)\n")
        for p in result.pages:
            md.append(f"### Page {p.page_number}\n")
            md.append(p.reading_order_text)
            md.append("\n")

        return "\n".join(md)

    @classmethod
    def to_tally_xml(cls, result: PipelineResult) -> str:
        """
        Generates standard TallyPrime / Tally.ERP 9 XML voucher.
        Enables seamless 1-click accounting sync without manual data entry.
        """
        envelope = Element("ENVELOPE")
        header = SubElement(envelope, "HEADER")
        SubElement(header, "TALLYREQUEST").text = "Import Data"

        body = SubElement(envelope, "BODY")
        import_data = SubElement(body, "IMPORTDATA")
        req_desc = SubElement(import_data, "REQUESTDESC")
        SubElement(req_desc, "REPORTNAME").text = "Vouchers"

        req_data = SubElement(import_data, "REQUESTDATA")
        tally_msg = SubElement(req_data, "TALLYMESSAGE")
        tally_msg.set("xmlns:UDF", "TallyUDF")

        # Voucher Node
        voucher = SubElement(tally_msg, "VOUCHER")
        voucher.set("VCHTYPE", "Purchase")
        voucher.set("ACTION", "Create")

        # Extract Fields
        entity_map = {e.entity_type: e.normalized for e in result.entities}
        inv_no = entity_map.get("invoice_number", result.filename.replace(".pdf", ""))
        inv_date = entity_map.get("date", "20260401").replace("/", "").replace("-", "")
        gstin = entity_map.get("gstin", "")
        total_amt = entity_map.get("amount", "0.00")

        SubElement(voucher, "DATE").text = inv_date
        SubElement(voucher, "VOUCHERTYPENAME").text = "Purchase"
        SubElement(voucher, "REFERENCE").text = inv_no
        SubElement(voucher, "VOUCHERNUMBER").text = inv_no
        SubElement(voucher, "PARTYLEDGERNAME").text = "Sundry Creditors"
        SubElement(voucher, "PARTYGSTIN").text = gstin
        SubElement(voucher, "NARRATION").text = f"Auto-imported by DocuForge AI from {result.filename}"

        # Ledger Entries (Credit Party, Debit Expense)
        # 1. Party Credit Ledger
        party_ledger = SubElement(voucher, "ALLLEDGERENTRIES.LIST")
        SubElement(party_ledger, "LEDGERNAME").text = "Sundry Creditors"
        SubElement(party_ledger, "ISDEEMEDPOSITIVE").text = "No"
        SubElement(party_ledger, "AMOUNT").text = total_amt

        # 2. Purchase Debit Ledger
        purch_ledger = SubElement(voucher, "ALLLEDGERENTRIES.LIST")
        SubElement(purch_ledger, "LEDGERNAME").text = "Purchase Account"
        SubElement(purch_ledger, "ISDEEMEDPOSITIVE").text = "Yes"
        SubElement(purch_ledger, "AMOUNT").text = f"-{total_amt}"

        raw_xml = tostring(envelope, encoding="utf-8")
        parsed = minidom.parseString(raw_xml)
        return parsed.toprettyxml(indent="  ")

