"""
DocuForge AI - Self-Healing Sequence Subsystem
Repairs broken OCR hyphenations, cross-page split sentences, duplicate bounding boxes, and missing sequences.
"""

from difflib import SequenceMatcher
import re
from typing import List, Tuple

from app.config import settings
from app.models.document import BoundingBox, OCRLine, HealingRecord


class SequenceHealerEngine:
    def __init__(
        self,
        similarity_threshold: float = settings.DEDUPLICATION_SIMILARITY_THRESHOLD,
        iou_threshold: float = settings.DEDUPLICATION_IOU_THRESHOLD,
    ):
        self.similarity_threshold = similarity_threshold
        self.iou_threshold = iou_threshold

    def heal_lines(self, lines: List[OCRLine]) -> Tuple[List[OCRLine], List[HealingRecord]]:
        records: List[HealingRecord] = []
        if not lines:
            return [], records

        # 1. Deduplicate Overlapping Detections
        deduped, dedup_records = self._deduplicate(lines)
        records.extend(dedup_records)

        # 2. Heal Broken Hyphenated Words
        healed, word_records = self._heal_hyphenated_words(deduped)
        records.extend(word_records)

        # 3. Clean Noise Characters
        cleaned = self._clean_ocr_noise(healed)

        return cleaned, records

    def heal_cross_page_splits(
        self,
        pages_lines: List[List[OCRLine]]
    ) -> Tuple[List[List[OCRLine]], List[HealingRecord]]:
        records: List[HealingRecord] = []
        if len(pages_lines) <= 1:
            return pages_lines, records

        for p_idx in range(len(pages_lines) - 1):
            curr_page = pages_lines[p_idx]
            next_page = pages_lines[p_idx + 1]

            if not curr_page or not next_page:
                continue

            last_line = curr_page[-1]
            first_next = next_page[0]

            last_text = last_line.text.rstrip()
            first_text = first_next.text.lstrip()

            if not last_text or not first_text:
                continue

            # Check if last line has no terminal punctuation and next line starts with lowercase
            terminal_chars = {".", "!", "?", ":", ";"}
            has_no_punct = last_text[-1] not in terminal_chars
            starts_lower = first_text[0].islower()

            if has_no_punct and starts_lower:
                # Merge into last line of current page
                merged_text = f"{last_text} {first_text}"
                last_line.text = merged_text
                # Remove the continuation fragment from next page
                next_page.pop(0)

                records.append(
                    HealingRecord(
                        action="cross_page_sentence_healed",
                        details={
                            "page_from": last_line.page,
                            "page_to": first_next.page,
                            "merged_fragment": first_text
                        },
                        page=last_line.page
                    )
                )

        return pages_lines, records

    def detect_sequence_drops(self, lines: List[OCRLine]) -> List[HealingRecord]:
        records: List[HealingRecord] = []
        # Look for leading numbers like "1.", "2.", "3."
        pattern = re.compile(r"^\s*([0-9]{1,3})[\.\)\-\s]")
        numbers: List[int] = []

        for line in lines:
            m = pattern.match(line.text)
            if m:
                try:
                    num = int(m.group(1))
                    numbers.append(num)
                except ValueError:
                    pass

        if len(numbers) >= 3:
            # Check for missing numbers in sequential ranges
            min_n = min(numbers)
            max_n = max(numbers)
            if max_n - min_n <= 50:
                expected_set = set(range(min_n, max_n + 1))
                missing = sorted(list(expected_set - set(numbers)))
                if missing:
                    records.append(
                        HealingRecord(
                            action="sequence_gap_detected",
                            details={
                                "expected_range": f"{min_n}..{max_n}",
                                "missing_indices": missing
                            },
                            page=lines[0].page if lines else 1
                        )
                    )

        return records

    def _deduplicate(self, lines: List[OCRLine]) -> Tuple[List[OCRLine], List[HealingRecord]]:
        records: List[HealingRecord] = []
        unique_lines: List[OCRLine] = []

        for line in lines:
            is_duplicate = False
            for existing in unique_lines:
                if existing.page != line.page:
                    continue

                # 1. Spatial IoU Check
                iou = line.bbox.iou(existing.bbox)
                # 2. String Similarity Ratio
                similarity = SequenceMatcher(None, line.text.lower(), existing.text.lower()).ratio()

                if iou >= self.iou_threshold and similarity >= self.similarity_threshold:
                    is_duplicate = True
                    # Keep whichever detected line holds higher confidence
                    if line.confidence > existing.confidence:
                        existing.text = line.text
                        existing.confidence = line.confidence
                        existing.bbox = line.bbox
                    records.append(
                        HealingRecord(
                            action="duplicate_bbox_removed",
                            details={"dropped_text": line.text, "iou": round(iou, 3)},
                            page=line.page
                        )
                    )
                    break

            if not is_duplicate:
                unique_lines.append(line)

        return unique_lines, records

    def _heal_hyphenated_words(self, lines: List[OCRLine]) -> Tuple[List[OCRLine], List[HealingRecord]]:
        records: List[HealingRecord] = []
        if len(lines) <= 1:
            return lines, records

        healed: List[OCRLine] = []
        skip_next = False

        for i in range(len(lines)):
            if skip_next:
                skip_next = False
                continue

            curr = lines[i]
            if curr.text.rstrip().endswith("-") and i + 1 < len(lines):
                nxt = lines[i + 1]
                if nxt.page == curr.page:
                    # Merge words
                    head = curr.text.rstrip()[:-1]
                    tail = nxt.text.lstrip()
                    merged_text = f"{head}{tail}"

                    new_bbox = BoundingBox(
                        x1=min(curr.bbox.x1, nxt.bbox.x1),
                        y1=min(curr.bbox.y1, nxt.bbox.y1),
                        x2=max(curr.bbox.x2, nxt.bbox.x2),
                        y2=max(curr.bbox.y2, nxt.bbox.y2),
                    )

                    healed.append(
                        OCRLine(
                            text=merged_text,
                            confidence=round((curr.confidence + nxt.confidence) / 2.0, 4),
                            bbox=new_bbox,
                            page=curr.page,
                            line_index=curr.line_index,
                            origin=curr.origin
                        )
                    )
                    records.append(
                        HealingRecord(
                            action="broken_word_healed",
                            details={"merged": merged_text, "parts": [curr.text, nxt.text]},
                            page=curr.page
                        )
                    )
                    skip_next = True
                    continue

            healed.append(curr)

        return healed, records

    def _clean_ocr_noise(self, lines: List[OCRLine]) -> List[OCRLine]:
        cleaned: List[OCRLine] = []
        for line in lines:
            t = line.text
            # Remove isolated border artifacts like "|", "~", "_" at ends
            t = re.sub(r"^[\s\|\~_]+|[\s\|\~_]+$", "", t)
            # Normalize internal spaces
            t = re.sub(r"\s+", " ", t).strip()
            if t:
                line.text = t
                cleaned.append(line)
        return cleaned

