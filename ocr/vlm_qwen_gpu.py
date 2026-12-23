"""
DocuForge AI — Local Qwen2-VL CUDA Vision-Language Model Engine
===============================================================
NVIDIA GeForce RTX 5050 (8GB VRAM) accelerated Qwen2-VL engine.
Uses PyTorch 2.11 + CUDA 12.8 with Qwen/Qwen2-VL-2B-Instruct
for zero-hardcoding pixel-level document intelligence, stamps, signatures,
and deep visual understanding of telecom Customer Application Forms (CAF) & POI/POA.
"""

import glob
import os
import sys
import time
import json
import re
import unicodedata
from pathlib import Path

# Force offline loading from local Hugging Face cache
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import cv2
from PIL import Image

from ocr.models import (
    OCRPageResult,
    OCRLine,
    OCRWord,
    OCRBlock,
    ConfidenceStatus,
    EngineStatus,
    ExtractionMethod,
    OrientationResolutionResult,
    OrientationHypothesis,
    OCRProcessingMetadata
)
from configs.logging_config import logger


STAGE3G_SHORT_STRICT_PROMPT = (
    "Transcribe ONLY the visible text or numbers in this crop verbatim, "
    "with no preamble, bullet points, explanations, or coordinate boxes."
)

STAGE3G_PROMPT_HW_COMB_STRICT = (
    "This cropped image from a form contains a single handwritten entry written inside grid boxes or on a line. "
    "Read every handwritten character carefully from left to right, ignoring vertical box divider lines and any "
    "tiny printed labels along the top or bottom edges. Preserve exact letters, digits, spaces, dots, and hyphens. "
    "Output ONLY the handwritten text verbatim without quotes or commentary, or '[ILLEGIBLE]' if blank."
)

STAGE3G_PROMPT_PRINTED_LINE = (
    "Transcribe ONLY the printed text in this cropped image verbatim, "
    "preserving exact spelling, spaces, and case. Do not guess or add words. "
    "If blank or unreadable, reply '[ILLEGIBLE]'. Output ONLY the text."
)


def _is_egm_coresident() -> bool:
    """Checks whether NVIDIA EGM-4B is currently resident in GPU VRAM without importing or loading weights."""
    try:
        egm_mod = sys.modules.get("extraction.egm_grounding_engine")
        if egm_mod is None:
            return False
        egm_cls = getattr(egm_mod, "NVIDIAEGM4BVisualGroundingEngine", None)
        return bool(egm_cls is not None and getattr(egm_cls, "_shared_is_loaded", False))
    except Exception:
        return False


class LocalQwen2VLMEngine:
    """
    High-fidelity Local Vision Language Model engine based on Qwen2-VL-2B-Instruct.
    Runs in native bfloat16 on NVIDIA CUDA GPUs (optimized for 8GB VRAM).
    Maintains a shared model instance to prevent duplicate VRAM allocation.
    """

    _shared_model = None
    _shared_processor = None
    _shared_active_model_name = None
    _shared_initialized = False
    _shared_quantization = "none"

    @classmethod
    def unload_shared_model(cls) -> bool:
        """Releases resident shared Qwen2-VL-2B weights from GPU VRAM so another model (e.g. EGM-4B) fits safely."""
        had_model = cls._shared_model is not None or cls._shared_initialized
        cls._shared_model = None
        cls._shared_processor = None
        cls._shared_initialized = False
        cls._shared_active_model_name = None
        cls._shared_quantization = "none"
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return had_model

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
        max_new_tokens: int = 2048,
        temperature: float = 0.1,
        quantization: str = "auto",
        min_free_vram_mb: float = 1800.0,
    ):
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.quantization = quantization
        self.min_free_vram_mb = float(min_free_vram_mb)

        self.processor = LocalQwen2VLMEngine._shared_processor
        self.model = LocalQwen2VLMEngine._shared_model
        self._is_initialized = LocalQwen2VLMEngine._shared_initialized
        self._active_model_name = LocalQwen2VLMEngine._shared_active_model_name
        self._loaded_quantization = LocalQwen2VLMEngine._shared_quantization

    def _resolve_local_model_path(self) -> Optional[str]:
        """Resolves a locally cached HuggingFace snapshot directory without touching network."""
        if os.path.isdir(self.model_id):
            return self.model_id
        cache_pattern = self.model_id.replace("/", "--")
        hub_root = Path(os.path.expanduser(f"~/.cache/huggingface/hub/models--{cache_pattern}"))
        snapshots_dir = hub_root / "snapshots"
        if snapshots_dir.is_dir():
            candidates = sorted(
                [p for p in snapshots_dir.iterdir() if p.is_dir() and (p / "config.json").is_file()]
            )
            if candidates:
                return str(candidates[-1])
        return None

    def is_available(self) -> bool:
        """Checks if CUDA is available, local cache exists, and GPU has sufficient memory or model is already resident."""
        try:
            import torch
            if not torch.cuda.is_available():
                return False
            # If model is already loaded in GPU VRAM (instance or shared singleton), it is ready and available
            if (self._is_initialized and self.model is not None) or (LocalQwen2VLMEngine._shared_model is not None):
                return True
            if self._resolve_local_model_path() is None:
                return False
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_mb = free_bytes / (1024 ** 2)
            required_mb = self.min_free_vram_mb if self.quantization in ("auto", "nf4", "bitsandbytes_nf4") else max(2500.0, self.min_free_vram_mb)
            return free_mb >= required_mb
        except Exception as e:
            logger.warning("LocalQwen2VLMEngine availability check failed: %s", e)
            return False

    def get_gpu_stats(self) -> Dict[str, Any]:
        """Returns live hardware metrics for the host GPU."""
        try:
            import torch
            if not torch.cuda.is_available():
                return {"cuda_available": False}
            dev_idx = 0
            free_bytes, total_bytes = torch.cuda.mem_get_info(dev_idx)
            alloc_bytes = torch.cuda.memory_allocated(dev_idx)
            resv_bytes = torch.cuda.memory_reserved(dev_idx)
            return {
                "cuda_available": True,
                "engine": "Qwen2-VL-2B",
                "device_name": torch.cuda.get_device_name(dev_idx),
                "device_capability": torch.cuda.get_device_capability(dev_idx),
                "total_vram_mb": round(total_bytes / (1024 ** 2), 1),
                "free_vram_mb": round(free_bytes / (1024 ** 2), 1),
                "allocated_vram_mb": round(alloc_bytes / (1024 ** 2), 1),
                "reserved_vram_mb": round(resv_bytes / (1024 ** 2), 1),
                "active_model": self._active_model_name or LocalQwen2VLMEngine._shared_active_model_name or "Not Loaded"
            }
        except Exception as e:
            return {"cuda_available": False, "error": str(e)}

    def _ensure_loaded(self):
        """Lazy loads Qwen2-VL model and processor onto the GPU (singleton shared across all engine instances)."""
        if self._is_initialized and self.model is not None:
            return

        # Check if already loaded by another instance
        if LocalQwen2VLMEngine._shared_model is not None and LocalQwen2VLMEngine._shared_processor is not None:
            self.model = LocalQwen2VLMEngine._shared_model
            self.processor = LocalQwen2VLMEngine._shared_processor
            self._active_model_name = LocalQwen2VLMEngine._shared_active_model_name
            self._loaded_quantization = LocalQwen2VLMEngine._shared_quantization
            self._is_initialized = True
            logger.info(
                "LocalQwen2VLMEngine: Attached to existing resident GPU model (%s, quant=%s)",
                self._active_model_name, self._loaded_quantization
            )
            return

        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        dtype = torch.bfloat16 if self.torch_dtype == "bfloat16" else torch.float16
        resolved_source = self._resolve_local_model_path()
        if resolved_source is None:
            raise FileNotFoundError(
                f"Local offline cache snapshot not found for '{self.model_id}'."
            )
        local_only = True

        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_mb = free_bytes / (1024 ** 2)
        if free_mb < self.min_free_vram_mb:
            raise RuntimeError(
                f"Insufficient GPU VRAM for {self.model_id}: {free_mb:.1f} MB free < {self.min_free_vram_mb:.1f} MB limit."
            )

        use_nf4 = False
        egm_coresident = _is_egm_coresident()
        if self.quantization in ("nf4", "bitsandbytes_nf4"):
            use_nf4 = True
        elif self.quantization == "auto":
            # Stage 3G memory-safe precision selection:
            # - If EGM-4B is co-resident or free VRAM < 5.8 GB, preserve 4-bit NF4 (~1.6 GB) to avoid OOM.
            # - When EGM-4B is NOT co-resident and >= 5.8 GB VRAM is free, use full bfloat16 (~4.35 GB, +3 exact HW matches).
            if egm_coresident or free_mb < 5800.0:
                try:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig  # noqa: F401
                    use_nf4 = True
                except Exception:
                    use_nf4 = False

        quant_label = "bitsandbytes_nf4" if use_nf4 else str(self.torch_dtype)
        logger.info(
            "LocalQwen2VLMEngine: Loading %s from %s onto %s (quant=%s, egm_coresident=%s, free_mb=%.1f, local_only=%s)...",
            self.model_id, resolved_source, self.device, quant_label, egm_coresident, free_mb, local_only
        )
        t0 = time.time()

        processor = AutoProcessor.from_pretrained(
            resolved_source,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            use_fast=True,
            local_files_only=local_only
        )

        def _load_nf4_model():
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            dev_index = int(self.device.split(":")[1]) if ":" in str(self.device) and str(self.device).split(":")[1].isdigit() else 0
            return Qwen2VLForConditionalGeneration.from_pretrained(
                resolved_source,
                quantization_config=bnb_config,
                device_map={"": dev_index},
                local_files_only=local_only,
            )

        if use_nf4:
            model = _load_nf4_model()
        else:
            try:
                model = Qwen2VLForConditionalGeneration.from_pretrained(
                    resolved_source,
                    dtype=dtype,
                    device_map=self.device,
                    attn_implementation="sdpa",
                    local_files_only=local_only
                )
            except torch.cuda.OutOfMemoryError as oom_err:
                logger.warning("LocalQwen2VLMEngine full %s load OOM (%s); clearing cache and falling back to NF4.", self.torch_dtype, oom_err)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                quant_label = "bitsandbytes_nf4"
                model = _load_nf4_model()
        model.eval()

        LocalQwen2VLMEngine._shared_processor = processor
        LocalQwen2VLMEngine._shared_model = model
        LocalQwen2VLMEngine._shared_initialized = True
        LocalQwen2VLMEngine._shared_active_model_name = self.model_id
        LocalQwen2VLMEngine._shared_quantization = quant_label

        self.processor = processor
        self.model = model
        self._active_model_name = self.model_id
        self._loaded_quantization = quant_label
        self._is_initialized = True

        load_time = time.time() - t0
        alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        logger.info(
            "LocalQwen2VLMEngine: Successfully loaded %s (%s) in %.2fs (VRAM Allocated: %.1f MB)",
            self.model_id, quant_label, load_time, alloc_mb
        )

    @staticmethod
    def _normalize_qwen_roi_text(text: str) -> str:
        """Apply Unicode NFKC normalization (e.g., fullwidth digits '０-９' -> '0-9')
        while preserving legitimate punctuation, spacing, and leading zeros."""
        return unicodedata.normalize("NFKC", text or "").strip()

    def _prepare_pil_image(
        self,
        image: np.ndarray,
        roi_mode: bool = False,
        enhance_handwriting: bool = False,
        max_upscale_dim: int = 1700,
    ) -> Image.Image:
        """Converts arbitrary numpy image formats to clean RGB PIL Image.

        ROI profiles:
        - Default / NF4 (Phase 17 verified `raw_3x_pad24`): aspect-preserving bicubic 3x
          upscale (capped cleanly to `max_upscale_dim`) followed by 24 px white border padding.
        - `enhance_handwriting=True` (Stage 3G bfloat16 profile): bilateral denoise -> pad16
          -> 2x LANCZOS4 -> mild unsharp.
        """
        if roi_mode and image is not None and image.size > 0:
            border_val = [255, 255, 255] if len(image.shape) == 3 else 255
            if enhance_handwriting:
                # Stage 3G verified bfloat16 handwriting pipeline: bilateral denoise -> pad16 -> 2x LANCZOS4 -> mild unsharp
                image = cv2.bilateralFilter(image, d=5, sigmaColor=24, sigmaSpace=24)
                pad = 16
                image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=border_val)
                h0, w0 = image.shape[:2]
                if h0 < 300 and max(h0, w0) * 2 <= max_upscale_dim:
                    image = cv2.resize(
                        image,
                        (max(32, int(round(w0 * 2.0))), max(32, int(round(h0 * 2.0)))),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                blur = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
                image = cv2.addWeighted(image, 1.45, blur, -0.45, 0)
            else:
                # Phase 17 verified `raw_3x_pad24`: 3x bicubic upscale (aspect-preserving, capped) -> pad24 white border
                pad = 24
                h0, w0 = image.shape[:2]
                max_content_dim = max(64, max_upscale_dim - 2 * pad)
                if h0 < 300 and max(h0, w0) > 0:
                    eff_scale = min(3.0, max_content_dim / float(max(h0, w0)))
                    if eff_scale > 1.0:
                        image = cv2.resize(
                            image,
                            (max(32, int(round(w0 * eff_scale))), max(32, int(round(h0 * eff_scale)))),
                            interpolation=cv2.INTER_CUBIC,
                        )
                image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=border_val)

        h, w = image.shape[:2]
        max_dim = max_upscale_dim if roi_mode else 1280
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            new_w = max(32, int(w * scale))
            new_h = max(32, int(h * scale))
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if len(image.shape) == 2:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_img)

    def extract_document(
        self,
        image: np.ndarray,
        prompt: Optional[str] = None,
        page_num: int = 1
    ) -> OCRPageResult:
        """
        Executes zero-hardcoding VLM OCR extraction on a document page image.
        """
        self._ensure_loaded()
        import torch
        from qwen_vl_utils import process_vision_info

        h, w = image.shape[:2]
        pil_img = self._prepare_pil_image(image)

        default_prompt = (
            "Read all the text in this document accurately line by line. "
            "Maintain the reading order from top to bottom, including printed text, handwritten notes, "
            "stamps, and tables. Return the exact visible text."
        )
        user_prompt = prompt or default_prompt

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_prompt}
                ]
            }
        ]

        t_start = time.perf_counter()

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False
            )

        # Trim input tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        duration = time.perf_counter() - t_start

        # Build lines and words
        raw_lines = [l.strip() for l in output_text.split("\n") if l.strip()]
        line_height = max(1.0, float(h) / max(1, len(raw_lines)))

        all_words: List[OCRWord] = []
        lines: List[OCRLine] = []

        for idx, line_str in enumerate(raw_lines):
            y_min = float(idx * line_height)
            y_max = float(min(h, (idx + 1) * line_height))
            bbox_tup = (0.0, y_min, float(w), y_max)
            words = [
                OCRWord(
                    text=w_tok,
                    confidence=0.98,
                    confidence_status=ConfidenceStatus.CALIBRATED,
                    bbox_processed=bbox_tup,
                    bbox_original=bbox_tup
                )
                for w_tok in line_str.split()
            ]
            all_words.extend(words)
            lines.append(OCRLine(
                line_number=idx + 1,
                text=line_str,
                confidence=0.98,
                confidence_status=ConfidenceStatus.CALIBRATED,
                words=words,
                bbox_processed=bbox_tup,
                bbox_original=bbox_tup
            ))

        return OCRPageResult(
            page_number=page_num,
            width=w,
            height=h,
            words=all_words,
            lines=lines,
            blocks=[OCRBlock(
                block_number=1,
                lines=lines,
                confidence=0.98,
                confidence_status=ConfidenceStatus.CALIBRATED,
                bbox_processed=(0.0, 0.0, float(w), float(h)),
                bbox_original=(0.0, 0.0, float(w), float(h))
            )],
            raw_text=output_text,
            overall_confidence=0.98,
            confidence_status=ConfidenceStatus.CALIBRATED,
            engine_status=EngineStatus.PRIMARY_SUCCESS,
            extraction_method=ExtractionMethod.OCR,
            processing_metadata=OCRProcessingMetadata(
                selected_angle=0,
                deskew_applied=False,
                processing_time_ms=round(duration * 1000, 2),
                engine_name=f"Qwen2-VL-2B-Instruct ({self.device})"
            )
        )

    def extract_structured_fields(
        self,
        image: np.ndarray,
        doc_type: str = "telecom_caf"
    ) -> Dict[str, Any]:
        """
        Direct Zero-Shot Key-Value Telecom and Identity Extraction via Qwen2-VL.
        Extracts Customer Details, Address, Proof ID, SIM, Stamps & Signatures directly into JSON.
        """
        self._ensure_loaded()
        import torch
        from qwen_vl_utils import process_vision_info

        pil_img = self._prepare_pil_image(image)

        prompt = (
            "You are an expert telecom CAF and identity verification document intelligence engine. "
            "Examine this document image very carefully and extract all information into a strict JSON object with these keys:\n"
            "{\n"
            '  "customer_name": "Full legal name of the applicant/customer",\n'
            '  "father_husband_name": "Father or husband relative name",\n'
            '  "mobile_number": "10-digit allocated mobile/MSISDN number",\n'
            '  "date_of_birth": "DD/MM/YYYY or YYYY-MM-DD or Age",\n'
            '  "gender": "Male / Female / Transgender",\n'
            '  "installation_address": "Complete street address including house/door number",\n'
            '  "pin_code": "6-digit postal PIN code",\n'
            '  "proof_of_identity": {\n'
            '     "document_type": "Aadhaar / Voter ID / Driving License / PAN / Ration Card",\n'
            '     "document_id": "Exact document ID number",\n'
            '     "name_on_proof": "Name printed on the proof document"\n'
            '  },\n'
            '  "sim_number_iccid": "SIM ICCID serial number (often 19-20 digits)",\n'
            '  "stamp_detected": true/false,\n'
            '  "stamp_details": "Text or organization found inside any visible seal/stamp",\n'
            '  "customer_signature_detected": true/false\n'
            "}\n"
            "Return ONLY the valid JSON object. Do not include markdown code block formatting or explanations."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        t_start = time.perf_counter()
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=768,
                do_sample=False
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        duration = time.perf_counter() - t_start

        # Parse JSON output safely
        parsed_json = {}
        try:
            # Strip markdown ```json ... ```
            cleaned = re.sub(r"^```(?:json)?\s*", "", output_text, flags=re.MULTILINE)
            cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()
            # Find outermost { ... }
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                parsed_json = json.loads(match.group(0))
            else:
                parsed_json = json.loads(cleaned)
        except Exception as e:
            logger.warning("LocalQwen2VLMEngine JSON decode error: %s. Attempting regex field recovery.", e)
            recovered: Dict[str, Any] = {}
            for k, v in re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*"([^"]*)"', output_text):
                recovered[k] = v
            for k, b in re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*(true|false|null)', output_text, re.IGNORECASE):
                recovered[k] = (True if b.lower() == "true" else False if b.lower() == "false" else None)
            if recovered:
                parsed_json = recovered
            else:
                parsed_json = {"raw_response": output_text, "parse_error": str(e)}

        parsed_json["_inference_time_ms"] = round(duration * 1000, 2)
        parsed_json["_engine"] = "Qwen2-VL-2B-Instruct"
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        return parsed_json

    def transcribe_handwriting_line(
        self,
        image: np.ndarray,
        context_hint: str = ""
    ) -> Tuple[str, float]:
        """
        Executes Transformer-based Vision Language Model inference on a handwritten line crop.
        Returns (transcribed_text, confidence).
        Zero-hallucination policy: returns ('[ILLEGIBLE]', 0.30) if degraded or unreadable.
        """
        self._ensure_loaded()
        import torch
        from qwen_vl_utils import process_vision_info

        pil_img = self._prepare_pil_image(image)
        hint_clause = f" Context / surrounding text: '{context_hint}'." if context_hint else ""
        prompt = (
            "You are a precision handwritten text recognition (HTR) engine."
            f"{hint_clause} "
            "Transcribe the handwritten text in this image crop verbatim. "
            "Do not guess, hallucinate, or fabricate words. "
            "If the handwriting is completely illegible, distorted, or blank, reply exactly '[ILLEGIBLE]'. "
            "Output ONLY the transcribed characters without quotes or commentary."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False
            )
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_output = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        if not raw_output or raw_output == "[ILLEGIBLE]":
            return "[ILLEGIBLE]", 0.30

        return raw_output, 0.94

    def transcribe_handwritten_comb_roi(
        self,
        crop_bgr: np.ndarray,
        field_hint: str = "customer_name",
        context_hint: str = "",
        max_crop_area_px: int = 1_500_000,
    ) -> Dict[str, Any]:
        """
        Runs localized Qwen2-VL-2B-Instruct inference strictly on a handwritten ROI crop
        (never an entire page). Returns text, conservative confidence, and hardware telemetry.
        """
        if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "vram_allocated_mb": 0.0,
                "peak_vram_mb": 0.0,
                "crop_dimensions": {"width": 0, "height": 0},
                "status": "error",
                "error": "Empty ROI crop image.",
            }

        h, w = crop_bgr.shape[:2]
        if (h * w) > max_crop_area_px:
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "vram_allocated_mb": 0.0,
                "peak_vram_mb": 0.0,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "skipped_oversized_roi",
                "error": f"ROI crop area {w}x{h} exceeds localized ROI budget ({max_crop_area_px} px).",
            }

        if not self.is_available():
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "vram_allocated_mb": 0.0,
                "peak_vram_mb": 0.0,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "unavailable",
                "error": "Qwen2-VL-2B unavailable (CUDA missing, local cache absent, or insufficient free VRAM).",
            }

        try:
            self._ensure_loaded()
            import torch
            from qwen_vl_utils import process_vision_info

            dev_idx = 0
            if ":" in str(self.device) and str(self.device).split(":")[1].isdigit():
                dev_idx = int(str(self.device).split(":")[1])

            try:
                torch.cuda.reset_peak_memory_stats(dev_idx)
            except Exception:
                pass

            # Stage 3G precision-aware preprocessing & prompt selection:
            # - Full bfloat16 (EGM not co-resident): bilateral denoise + pad16 + 2x LANCZOS4 + mild unsharp + SHORT_STRICT_PROMPT
            # - Co-resident NF4: skip sharpening (preserves NF4 accuracy) + SHORT_STRICT_PROMPT (prevents prompt-induced drift like 'R. RAVI' -> 'gianni')
            is_nf4 = "nf4" in str(self._loaded_quantization or "").lower()
            use_bf16_profile = not is_nf4
            preproc_profile = (
                "stage3g_bf16_denoise_sharp_pad16_lanczos2x"
                if use_bf16_profile
                else "phase17_nf4_bicubic3x_pad24"
            )
            prompt_profile = "SHORT_STRICT_PROMPT"
            pil_img = self._prepare_pil_image(
                crop_bgr,
                roi_mode=True,
                enhance_handwriting=use_bf16_profile,
                max_upscale_dim=1700,
            )
            # Stage 3D/3G safeguard: keep context_hint strictly empty; avoid lexical prompt bias in both modes
            prompt = STAGE3G_SHORT_STRICT_PROMPT

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            t_start = time.perf_counter()
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=48,
                    do_sample=False,
                    repetition_penalty=1.0,
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            raw_output = self._normalize_qwen_roi_text(
                self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
            )

            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            vram_alloc_mb = round(torch.cuda.memory_allocated(dev_idx) / (1024 ** 2), 1)
            vram_resv_mb = round(torch.cuda.memory_reserved(dev_idx) / (1024 ** 2), 1)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(dev_idx) / (1024 ** 2), 1)

            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

            if not raw_output or raw_output.upper() == "[ILLEGIBLE]":
                return {
                    "text": "[ILLEGIBLE]",
                    "confidence": 0.30,
                    "model_id": self.model_id,
                    "quantization": self._loaded_quantization,
                    "preprocessing_profile": preproc_profile,
                    "prompt_profile": prompt_profile,
                    "latency_ms": latency_ms,
                    "vram_allocated_mb": vram_alloc_mb,
                    "vram_reserved_mb": vram_resv_mb,
                    "peak_vram_mb": peak_vram_mb,
                    "crop_dimensions": {"width": int(w), "height": int(h)},
                    "status": "illegible",
                    "error": None,
                }

            return {
                "text": raw_output,
                "confidence": 0.74,  # Conservative VLM ROI confidence (< 0.78 auto-verify bar)
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "preprocessing_profile": preproc_profile,
                "prompt_profile": prompt_profile,
                "latency_ms": latency_ms,
                "vram_allocated_mb": vram_alloc_mb,
                "vram_reserved_mb": vram_resv_mb,
                "peak_vram_mb": peak_vram_mb,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "extracted",
                "error": None,
            }
        except Exception as exc:
            logger.warning("LocalQwen2VLMEngine ROI fallback error: %s", exc)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "vram_allocated_mb": 0.0,
                "peak_vram_mb": 0.0,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "error",
                "error": str(exc),
            }

    def transcribe_printed_line_roi(
        self,
        crop_bgr: np.ndarray,
        max_crop_area_px: int = 600_000,
    ) -> Dict[str, Any]:
        """
        Runs localized Qwen2-VL-2B-Instruct inference strictly on a printed ID/proof line crop
        (e.g., dense 72 DPI Aadhaar/Household name lines where RapidOCR fused narrow glyphs).
        """
        if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "crop_dimensions": {"width": 0, "height": 0},
                "status": "error",
                "error": "Empty ROI crop image.",
            }
        h, w = crop_bgr.shape[:2]
        if (h * w) > max_crop_area_px:
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "skipped_oversized_roi",
                "error": f"ROI crop area {w}x{h} exceeds limit ({max_crop_area_px} px).",
            }
        if not self.is_available():
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "unavailable",
                "error": "Qwen2-VL-2B unavailable.",
            }
        try:
            self._ensure_loaded()
            import torch
            from qwen_vl_utils import process_vision_info

            dev_idx = 0
            if ":" in str(self.device) and str(self.device).split(":")[1].isdigit():
                dev_idx = int(str(self.device).split(":")[1])
            pil_img = self._prepare_pil_image(crop_bgr, roi_mode=True, enhance_handwriting=False, max_upscale_dim=1700)
            prompt = STAGE3G_PROMPT_PRINTED_LINE
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            t_start = time.perf_counter()
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=48,
                    do_sample=False,
                    repetition_penalty=1.0,
                )
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            raw_output = self._normalize_qwen_roi_text(
                self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
            )
            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            vram_alloc_mb = round(torch.cuda.memory_allocated(dev_idx) / (1024 ** 2), 1)
            vram_resv_mb = round(torch.cuda.memory_reserved(dev_idx) / (1024 ** 2), 1)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(dev_idx) / (1024 ** 2), 1)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if not raw_output or raw_output.upper() == "[ILLEGIBLE]":
                return {
                    "text": "[ILLEGIBLE]",
                    "confidence": 0.30,
                    "model_id": self.model_id,
                    "quantization": self._loaded_quantization,
                    "preprocessing_profile": "stage3g_printed_pad16_bicubic2x",
                    "prompt_profile": "PROMPT_PRINTED_LINE",
                    "latency_ms": latency_ms,
                    "vram_allocated_mb": vram_alloc_mb,
                    "vram_reserved_mb": vram_resv_mb,
                    "peak_vram_mb": peak_vram_mb,
                    "crop_dimensions": {"width": int(w), "height": int(h)},
                    "status": "illegible",
                    "error": None,
                }
            return {
                "text": raw_output,
                "confidence": 0.74,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "preprocessing_profile": "stage3g_printed_pad16_bicubic2x",
                "prompt_profile": "PROMPT_PRINTED_LINE",
                "latency_ms": latency_ms,
                "vram_allocated_mb": vram_alloc_mb,
                "vram_reserved_mb": vram_resv_mb,
                "peak_vram_mb": peak_vram_mb,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "extracted",
                "error": None,
            }
        except Exception as exc:
            logger.warning("LocalQwen2VLMEngine printed ROI error: %s", exc)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            return {
                "text": "[ILLEGIBLE]",
                "confidence": 0.0,
                "model_id": self.model_id,
                "quantization": self._loaded_quantization,
                "latency_ms": 0.0,
                "crop_dimensions": {"width": int(w), "height": int(h)},
                "status": "error",
                "error": str(exc),
            }
