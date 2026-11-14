"""
DocuForge Telecom KYC Appliance - Local Model Registry
Registers local, on-premise open-source computer vision & layout models.
Ensures zero external cloud API dependencies.
"""

from typing import Dict, Any

SUPPORTED_LOCAL_MODELS = {
    "comb_segmenter": {
        "engine": "OpenCV Morphological Profiler",
        "type": "Classical Morphometry",
        "weights_required": False,
        "device": "CPU"
    },
    "omr_detector": {
        "engine": "Otsu Adaptive Thresholding & Contour Moments",
        "type": "Classical Vision",
        "weights_required": False,
        "device": "CPU"
    },
    "chrominance_segmenter": {
        "engine": "HSV Color Space Blue-Ink Isolator",
        "type": "Classical Color Filtering",
        "weights_required": False,
        "device": "CPU"
    },
    "local_ocr_engine": {
        "engine": "Local PP-OCRv4 / Tesseract OCR / TrOCR (Self-Hosted)",
        "type": "Deep Learning / On-Premise Weights",
        "weights_path": "models/weights/",
        "device": "CPU/ONNX/GPU",
        "cloud_dependent": False
    },
    "nlp_matcher": {
        "engine": "Jaro-Winkler Token Initialism Evaluator",
        "type": "Deterministic NLP",
        "weights_required": False,
        "device": "CPU"
    }
}

def get_model_spec(model_name: str) -> Dict[str, Any]:
    """Returns local model execution specification."""
    return SUPPORTED_LOCAL_MODELS.get(model_name, {})

