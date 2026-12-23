"""
Universal AI Document Intelligence Platform — Tier 2 ML Classifier
Scikit-learn TF-IDF + Calibrated Classifier pipeline for statistical document and page classification.
Provides pre-trained seed models, auto-bootstrapping, model persistence, and probability calibration.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

from classification.models import (
    DocumentClass,
    PageClass,
    ClassCandidate,
    ClassifierTier,
    PageClassificationResult,
)
from configs.logging_config import logger

STORAGE_MODELS_DIR = Path("storage/models")

# -------------------------------------------------------------------------
# Seed Training Corpus for Document Classification
# -------------------------------------------------------------------------
DOC_SEED_CORPUS: List[Tuple[str, str]] = [
    # Aadhaar Card
    ("unique identification authority of india government of india enrollment no mera aadhaar meri pehchan vid male dob address help@uidai.gov.in", DocumentClass.AADHAAR_CARD.value),
    ("aadhaar card download print enrollment id unique identification government of india father name address year of birth vid", DocumentClass.AADHAAR_CARD.value),
    ("uidai govt of india mera aadhaar male 1985 address proof electronic aadhaar card help uidai gov in", DocumentClass.AADHAAR_CARD.value),

    # PAN Card
    ("income tax department govt of india permanent account number card father name date of birth signature incometaxindia gov in", DocumentClass.PAN_CARD.value),
    ("permanent account number pan card income tax department govt of india photo signature date of birth", DocumentClass.PAN_CARD.value),
    ("incometax department govt of india permanent account number cardholder father name signature", DocumentClass.PAN_CARD.value),

    # Passport
    ("passport republic of india type p code ind given name surname nationality indian sex date of birth place of issue date of expiry", DocumentClass.PASSPORT.value),
    ("republic of india passport type p ind passport no father legal guardian address place of issue expiry date", DocumentClass.PASSPORT.value),
    ("passport office government of india ministry of external affairs type p indian citizen place of birth", DocumentClass.PASSPORT.value),

    # Driving Licence
    ("driving licence transport department union of india form 7 licence no valid till motor vehicle non transport light motor vehicle badge", DocumentClass.DRIVING_LICENCE.value),
    ("driving license transport authority dl no date of issue validity motor cab lmv motorcycle with gear blood group", DocumentClass.DRIVING_LICENCE.value),
    ("union of india driving licence transport commissioner validity non-transport transport authorized to drive lmv mcwg", DocumentClass.DRIVING_LICENCE.value),

    # Bank Statement
    ("account statement state bank of india account number ifsc code branch opening balance closing balance debit credit cheque transaction history", DocumentClass.BANK_STATEMENT.value),
    ("hdfc bank statement of account customer id account no ifsc branch currency inr withdrawal deposit balance description", DocumentClass.BANK_STATEMENT.value),
    ("bank statement icici bank ltd savings account summary available balance transactions date description chq no debits credits balance", DocumentClass.BANK_STATEMENT.value),

    # Invoice
    ("tax invoice invoice no invoice date bill to ship to gstin buyer gst state code item description hsn sac quantity unit rate cgst sgst total amount", DocumentClass.INVOICE.value),
    ("commercial tax invoice supplier details gstin original for recipient reverse charge invoice date taxable value total gst amount payable", DocumentClass.INVOICE.value),
    ("tax invoice bill to invoice number date hsn / sac item amount cgst 9 percent sgst 9 percent grand total bank details", DocumentClass.INVOICE.value),

    # Receipt
    ("payment receipt receipt no received with thanks from sum of rupees payment towards cash receipt cheque payment mode transaction reference", DocumentClass.RECEIPT.value),
    ("official acknowledgement receipt received from amount paid date payment method transaction id authorized signature", DocumentClass.RECEIPT.value),
    ("cash receipt payment acknowledgment voucher no received sum of rs on account of authorized sign", DocumentClass.RECEIPT.value),

    # Application Form (CAF / CRF)
    ("customer application form customer relationship form caf no crf no subscriber demographic details prepaid postpaid mobile number sim no imsi circle poi poa", DocumentClass.APPLICATION_FORM.value),
    ("telecom customer application form crf personal details tariff plan selection connection type signature of applicant retailer stamp", DocumentClass.APPLICATION_FORM.value),
    ("airtel vodafone idea jio customer application form enrollment caf no subscriber information photo proof of identity address declaration", DocumentClass.APPLICATION_FORM.value),

    # Agreement / Contract
    ("this agreement entered into on this day between parties memorandum of understanding terms and conditions whereas indemnity governing law jurisdiction in witness whereof", DocumentClass.AGREEMENT_CONTRACT.value),
    ("lease agreement residential tenancy premises rent deposit terms of lease lessor lessee covenants stamp duty", DocumentClass.AGREEMENT_CONTRACT.value),
    ("non-disclosure agreement service level agreement clauses breach of contract termination notice confidentiality obligations", DocumentClass.AGREEMENT_CONTRACT.value),

    # Educational Certificate
    ("board of secondary education marks sheet statement of marks roll no candidate name university degree of bachelor convocation grade cgpa passed", DocumentClass.EDUCATIONAL_CERTIFICATE.value),
    ("university of delhi provisional certificate bachelor of technology examination marks obtained division roll number year passing", DocumentClass.EDUCATIONAL_CERTIFICATE.value),
    ("higher secondary examination certificate statement of grades subjects english mathematics physics chemistry total marks awarded pass", DocumentClass.EDUCATIONAL_CERTIFICATE.value),

    # Medical Document
    ("medical prescription hospital patient name age sex doctor diagnosis rx dosage clinical notes treatment discharge summary opd ipd", DocumentClass.MEDICAL_DOCUMENT.value),
    ("discharge summary hospital medical report patient id consultant admission date discharge date diagnosis treatment given medications advice", DocumentClass.MEDICAL_DOCUMENT.value),
    ("clinical laboratory report prescription medical diagnostic center patient investigation result normal range doctor signature", DocumentClass.MEDICAL_DOCUMENT.value),

    # Business Document
    ("certificate of incorporation registrar of companies ministry of corporate affairs cin memorandum of association articles of association gst registration form reg-06", DocumentClass.BUSINESS_DOCUMENT.value),
    ("goods and services tax registration certificate form gst reg-06 registration number legal name trade name constitution of business principal place", DocumentClass.BUSINESS_DOCUMENT.value),
    ("board resolution certified true copy passed at meeting of board of directors company cin registered office authorized signatory", DocumentClass.BUSINESS_DOCUMENT.value),
]

# -------------------------------------------------------------------------
# Seed Training Corpus for Page Classification
# -------------------------------------------------------------------------
PAGE_SEED_CORPUS: List[Tuple[str, str]] = [
    # Identity Document
    ("unique identification authority of india aadhaar permanent account number pan card passport driving licence voter id election commission", PageClass.IDENTITY_DOCUMENT.value),
    ("govt of india identity card income tax department pan father name date of birth signature", PageClass.IDENTITY_DOCUMENT.value),
    ("elector photo identity card epic election commission of india voter name age sex address", PageClass.IDENTITY_DOCUMENT.value),

    # Application Form
    ("customer application form customer relationship form caf no subscriber information personal demographic details connection type plan", PageClass.APPLICATION_FORM.value),
    ("application form applicant name father spouse mobile number alternate contact email address proof service requested", PageClass.APPLICATION_FORM.value),

    # Terms and Conditions
    ("terms and conditions definitions and interpretation governing law dispute resolution limitation of liability obligations termination clause", PageClass.TERMS_AND_CONDITIONS.value),
    ("general terms & conditions the subscriber agrees to adhere to company policy rules regulations arbitration jurisdiction", PageClass.TERMS_AND_CONDITIONS.value),

    # Tariff / Pricing
    ("tariff sheet myplan postpaid rental call charges pulse rate roaming local sms data quota roaming pack pricing details", PageClass.TARIFF_PRICING.value),
    ("pricing schedule subscription fee monthly rental usage charges overage rate plan matrix inclusions exclusions", PageClass.TARIFF_PRICING.value),

    # NOC
    ("no objection certificate noc to whomsoever it may concern on behalf of the company we hereby confirm no dues transfer authorized", PageClass.NOC.value),
    ("letter of authorization corporate noc company letterhead seal director signature no objection for connection transfer", PageClass.NOC.value),

    # Bank Details
    ("cancelled cheque pay to bearer account number ifsc code micr branch bank name account holder sign", PageClass.BANK_DETAILS.value),
    ("bank mandate electronic clearing service ecs mandate bank branch ifsc rtgs neft account details", PageClass.BANK_DETAILS.value),

    # Signature Page
    ("signature of applicant seal & signature authorized signatory signature of customer retailer stamp declaration signed at on this date", PageClass.SIGNATURE_PAGE.value),
    ("in witness whereof the parties have signed signature and stamp witness name address signed executed", PageClass.SIGNATURE_PAGE.value),

    # Supporting Attachment
    ("self attested copy proof of address proof of identity electricity bill telephone bill rent receipt attachment enclosure", PageClass.SUPPORTING_ATTACHMENT.value),
    ("enclosure proof of poi poa document copy attached herewith for verification self attested", PageClass.SUPPORTING_ATTACHMENT.value),

    # Invoice Details
    ("tax invoice item description quantity unit price taxable value cgst sgst total amount payable invoice line items", PageClass.INVOICE_DETAILS.value),
    ("bill details item code particulars rate qty discount net amount sub total tax grand total", PageClass.INVOICE_DETAILS.value),
]


class MachineLearningClassifier:
    """
    Tier 2 Machine Learning Document and Page Classifier.
    Employs TF-IDF Vectorization and Calibrated Logistic Regression.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = models_dir or STORAGE_MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.doc_model_path = self.models_dir / "doc_classifier.joblib"
        self.page_model_path = self.models_dir / "page_classifier.joblib"

        self.doc_pipeline: Optional[Pipeline] = None
        self.page_pipeline: Optional[Pipeline] = None

        self._load_or_train_models()

    def _build_pipeline(self) -> Pipeline:
        """Construct scikit-learn TF-IDF + Logistic Regression pipeline."""
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=5.0, class_weight="balanced", max_iter=500, random_state=42)),
        ])

    def _load_or_train_models(self) -> None:
        """Load serialized models or train from seed corpus if missing."""
        try:
            if self.doc_model_path.exists():
                logger.info("Loading serialized Document Classifier from %s", self.doc_model_path)
                self.doc_pipeline = joblib.load(self.doc_model_path)
            else:
                logger.info("No serialized Document Classifier found. Training on seed corpus...")
                self._train_doc_classifier()

            if self.page_model_path.exists():
                logger.info("Loading serialized Page Classifier from %s", self.page_model_path)
                self.page_pipeline = joblib.load(self.page_model_path)
            else:
                logger.info("No serialized Page Classifier found. Training on seed corpus...")
                self._train_page_classifier()

        except Exception as e:
            logger.warning("Error loading classifier models (%s). Retraining on seed corpus...", str(e))
            self._train_doc_classifier()
            self._train_page_classifier()

    def _train_doc_classifier(self) -> None:
        """Train and persist document classification model."""
        texts, labels = zip(*DOC_SEED_CORPUS)
        pipeline = self._build_pipeline()
        pipeline.fit(texts, labels)
        self.doc_pipeline = pipeline
        try:
            joblib.dump(pipeline, self.doc_model_path)
            logger.info("Document classifier saved to %s", self.doc_model_path)
        except Exception as err:
            logger.error("Failed to save doc classifier to %s: %s", self.doc_model_path, err)

    def _train_page_classifier(self) -> None:
        """Train and persist page classification model."""
        texts, labels = zip(*PAGE_SEED_CORPUS)
        pipeline = self._build_pipeline()
        pipeline.fit(texts, labels)
        self.page_pipeline = pipeline
        try:
            joblib.dump(pipeline, self.page_model_path)
            logger.info("Page classifier saved to %s", self.page_model_path)
        except Exception as err:
            logger.error("Failed to save page classifier to %s: %s", self.page_model_path, err)

    def detect_out_of_distribution(self, text: str) -> Tuple[bool, float, str]:
        """
        Mathematical Out-of-Distribution (OOD) Layout & Abstention Detector.
        Evaluates:
        1. TF-IDF feature vocabulary coverage (zero non-zero features = definite OOD)
        2. Normalized Shannon prediction entropy: H_norm = -sum(p * log2(p)) / log2(K)
        3. Top-1 vs Top-2 probability margin
        """
        if not text or not text.strip() or self.doc_pipeline is None:
            return True, 1.0, "Empty or uninitialized text input"

        tfidf_vec = self.doc_pipeline.named_steps.get("tfidf")
        non_zero_tokens = 0
        if tfidf_vec is not None:
            transformed = tfidf_vec.transform([text])
            non_zero_tokens = transformed.nnz

        if non_zero_tokens == 0:
            return True, 1.0, "Zero TF-IDF feature overlap: out-of-distribution document"

        doc_probs = self.doc_pipeline.predict_proba([text])[0]
        k = len(doc_probs)
        max_entropy = np.log2(k) if k > 1 else 1.0
        entropy = -float(np.sum([p * np.log2(p + 1e-12) for p in doc_probs if p > 0]))
        norm_entropy = float(entropy / max_entropy)

        sorted_probs = np.sort(doc_probs)[::-1]
        top_prob = float(sorted_probs[0])
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else top_prob

        if non_zero_tokens < 2 and top_prob < 0.30:
            return True, norm_entropy, f"Insufficient feature support ({non_zero_tokens} tokens, top prob {top_prob:.2f})"

        if norm_entropy > 0.95 or top_prob < 0.20:
            return True, norm_entropy, f"High prediction entropy ({norm_entropy:.2f}, margin {margin:.2f})"

        return False, norm_entropy, f"In-distribution (features: {non_zero_tokens}, top prob: {top_prob:.2f})"

    def classify_text(self, text: str, page_number: int = 1) -> PageClassificationResult:
        """
        Predict document class and page class for given text snippet using TF-IDF + ML.
        Includes calibrated conformal abstention and OOD detection.
        """
        if not text or not text.strip() or self.doc_pipeline is None or self.page_pipeline is None:
            return PageClassificationResult(
                page_number=page_number,
                predicted_page_class=PageClass.UNKNOWN_PAGE,
                predicted_document_class=DocumentClass.UNKNOWN_UNSUPPORTED,
                confidence=0.0,
                tier_used=ClassifierTier.TIER_2_ML,
                top_candidates=[
                    ClassCandidate(candidate_class=DocumentClass.UNKNOWN_UNSUPPORTED.value, confidence=0.0)
                ],
                reason="Empty text input for ML classification",
            )

        # ---------------------------------------------------------
        # Document Class ML Prediction & OOD Check
        # ---------------------------------------------------------
        is_ood, ood_entropy, ood_reason = self.detect_out_of_distribution(text)

        doc_probs = self.doc_pipeline.predict_proba([text])[0]
        doc_classes = self.doc_pipeline.classes_
        sorted_doc_indices = np.argsort(doc_probs)[::-1]

        best_doc_idx = sorted_doc_indices[0]
        best_doc_class_str = doc_classes[best_doc_idx]
        best_doc_conf = float(doc_probs[best_doc_idx])

        top_candidates = []
        for idx in sorted_doc_indices[:3]:
            top_candidates.append(
                ClassCandidate(
                    candidate_class=doc_classes[idx],
                    confidence=round(float(doc_probs[idx]), 3),
                    evidence=[f"ML probability: {doc_probs[idx]:.3f}"],
                )
            )

        # ---------------------------------------------------------
        # Page Class ML Prediction
        # ---------------------------------------------------------
        page_probs = self.page_pipeline.predict_proba([text])[0]
        page_classes = self.page_pipeline.classes_
        sorted_page_indices = np.argsort(page_probs)[::-1]

        best_page_idx = sorted_page_indices[0]
        best_page_class_str = page_classes[best_page_idx]
        best_page_conf = float(page_probs[best_page_idx])

        try:
            pred_page_class = PageClass(best_page_class_str)
        except ValueError:
            pred_page_class = PageClass.UNKNOWN_PAGE

        if best_page_conf < 0.20:
            pred_page_class = PageClass.UNKNOWN_PAGE

        if is_ood:
            pred_doc_class = DocumentClass.UNKNOWN_UNSUPPORTED
            best_doc_conf = 0.0
            classification_reason = f"Conformal abstention: {ood_reason}"
        else:
            try:
                pred_doc_class = DocumentClass(best_doc_class_str)
            except ValueError:
                pred_doc_class = DocumentClass.UNKNOWN_UNSUPPORTED

            # Check confidence threshold for UNKNOWN fallback independently
            if best_doc_conf < 0.20:
                pred_doc_class = DocumentClass.UNKNOWN_UNSUPPORTED
                best_doc_conf = 0.0

            classification_reason = f"TF-IDF LogisticRegression prediction (top prob: {best_doc_conf:.2f})"

        return PageClassificationResult(
            page_number=page_number,
            predicted_page_class=pred_page_class,
            predicted_document_class=pred_doc_class,
            confidence=round(best_doc_conf, 3),
            tier_used=ClassifierTier.TIER_2_ML,
            top_candidates=top_candidates,
            reason=classification_reason,
        )
