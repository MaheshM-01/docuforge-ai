"""
DocuForge Enterprise Telecom KYC - Pure In-Memory PDF Dossier Rasterizer
High-throughput, zero-disk-thrashing rasterization utilizing PyMuPDF (fitz) and OpenCV.
"""

from pathlib import Path
from typing import List, Union
import cv2
import fitz  # PyMuPDF
import numpy as np


class DossierRasterizer:
    """Renders multi-page PDF dossiers into OpenCV BGR numpy images in memory."""

    @classmethod
    def rasterize(
        cls,
        input_source: Union[str, Path, bytes],
        default_dpi: int = 200
    ) -> List[np.ndarray]:
        """
        Renders or extracts all pages from a multi-page PDF or single image file.
        
        Args:
            input_source: File path (str/Path) or raw byte buffer.
            default_dpi: Rendering resolution for vector PDF pages.
        
        Returns:
            List of 3-channel BGR numpy arrays (one per document page).
        """
        # If input is raw bytes
        if isinstance(input_source, bytes):
            # Check if PDF header (%PDF)
            if input_source.startswith(b"%PDF"):
                doc = fitz.open(stream=input_source, filetype="pdf")
                return cls._extract_pages_from_fitz_doc(doc, default_dpi)
            else:
                nparr = np.frombuffer(input_source, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                return [img] if img is not None else []

        # If input is a file path
        path = Path(input_source)
        if not path.exists():
            raise FileNotFoundError(f"Dossier source not found at: {path}")

        if path.suffix.lower() == ".pdf":
            doc = fitz.open(str(path))
            return cls._extract_pages_from_fitz_doc(doc, default_dpi)
        else:
            img = cv2.imread(str(path))
            return [img] if img is not None else []

    @classmethod
    def _extract_pages_from_fitz_doc(cls, doc: fitz.Document, dpi: int) -> List[np.ndarray]:
        """Extracts high-resolution images or renders pixmaps for each PDF page."""
        pages: List[np.ndarray] = []
        try:
            for page in doc:
                img_list = page.get_images(full=True)
                # If page contains exactly one full-page embedded image, extract bytes directly
                if len(img_list) == 1:
                    xref = img_list[0][0]
                    base_image = doc.extract_image(xref)
                    img_bytes = base_image["image"]
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if img is not None and img.shape[0] > 600 and img.shape[1] > 400:
                        pages.append(img)
                        continue

                # Otherwise render high-resolution raster pixmap in memory
                pix = page.get_pixmap(dpi=dpi)
                img_data = pix.tobytes("png")
                pix = None  # Free C-heap memory immediately
                nparr = np.frombuffer(img_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    pages.append(img)
        finally:
            doc.close()

        return pages

    @classmethod
    def deskew_image(cls, image: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
        """Corrects slight rotational skew (+/- 10 degrees) using minAreaRect on ink contours."""
        if image is None or image.size == 0:
            return image

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Downsample for ultra-fast skew detection
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (min(800, w), int(h * (min(800, w) / float(w)))))
        
        _, thresh = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 100:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 0.6 or abs(angle) > max_angle:
            return image

        # Rotate around center
        center = (w // 2, h // 2)
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        deskewed = cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return deskewed
