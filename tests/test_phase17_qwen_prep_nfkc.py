"""Focused Phase 17 tests for Qwen2-VL-2B raw_3x_pad24 preprocessing
(with safe dimension cap and aspect-ratio preservation) and NFKC normalization."""

import numpy as np

from ocr.vlm_qwen_gpu import LocalQwen2VLMEngine


def test_prepare_pil_image_nf4_raw_3x_pad24_and_white_border():
    eng = LocalQwen2VLMEngine()
    crop = np.zeros((50, 300, 3), dtype=np.uint8)
    pil = eng._prepare_pil_image(crop, roi_mode=True, enhance_handwriting=False, max_upscale_dim=1700)
    # 300*3 + 48 = 948, 50*3 + 48 = 198
    assert pil.size == (948, 198)
    arr = np.array(pil)
    assert tuple(arr[0, 0]) == (255, 255, 255)
    assert tuple(arr[23, 23]) == (255, 255, 255)
    assert tuple(arr[24, 24]) == (0, 0, 0)
    assert tuple(arr[-1, -1]) == (255, 255, 255)


def test_prepare_pil_image_respects_max_upscale_dim_cap_and_aspect_ratio():
    eng = LocalQwen2VLMEngine()
    wide_crop = np.zeros((60, 720, 3), dtype=np.uint8)
    pil = eng._prepare_pil_image(wide_crop, roi_mode=True, enhance_handwriting=False, max_upscale_dim=1700)
    # 720*3 = 2160 > 1652 (1700 - 48), so capped cleanly at max_dim=1700 while preserving aspect ratio.
    assert max(pil.size) <= 1700
    assert pil.width == 1700
    inner_ratio = (pil.width - 48) / float(pil.height - 48)
    orig_ratio = 720.0 / 60.0
    assert abs(inner_ratio - orig_ratio) <= 0.4


def test_prepare_pil_image_full_page_path_unchanged():
    eng = LocalQwen2VLMEngine()
    full_page = np.zeros((1600, 1200, 3), dtype=np.uint8)
    pil = eng._prepare_pil_image(full_page, roi_mode=False)
    assert max(pil.size) == 1280
    assert tuple(np.array(pil)[0, 0]) == (0, 0, 0)


def test_normalize_qwen_roi_text_nfkc_fullwidth_digits_and_punctuation():
    norm = LocalQwen2VLMEngine._normalize_qwen_roi_text
    # Fullwidth digits -> ASCII digits with leading zeros preserved
    assert norm("０１０１１９５５") == "01011955"
    assert norm("９００００００００４") == "9000000004"
    assert norm("００７８９") == "00789"
    # Mixed punctuation, hyphen, slash, period, and spacing preserved
    assert norm("  01／01／1955  ") == "01/01/1955"
    assert norm("5－3689") == "5-3689"
    assert norm("R. RAVI") == "R. RAVI"
    assert norm("8991000000000000009U") == "8991000000000000009U"
    # Empty / None safety
    assert norm("") == ""
    assert norm(None) == ""
