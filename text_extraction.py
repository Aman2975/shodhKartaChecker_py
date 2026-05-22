import pdfplumber
import pytesseract
from PIL import Image
import io
import fitz  # PyMuPDF — for converting PDF pages to images for OCR
import os
import subprocess

# Configure pytesseract path (Windows)
TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Verify tesseract exists
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.pytesseract_cmd = TESSERACT_PATH
    print(f"✓ Tesseract found at: {TESSERACT_PATH}")
else:
    print(f"✗ Tesseract NOT found at: {TESSERACT_PATH}")


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract text from uploaded files based on type.

    Supports:
    - PDF: uses pdfplumber for text-based PDFs;
           falls back to Tesseract OCR for scanned/image-only PDFs
    - Images (PNG, JPG, JPEG, TIFF, BMP, WEBP): Tesseract OCR
    - TXT: plain decode
    - DOCX: python-docx
    """
    ext = filename.lower().rsplit(".", 1)[-1]

    # ── Plain text ──────────────────────────────────────────────────────────────
    if ext == "txt":
        text = file_bytes.decode("utf-8", errors="ignore")
        return _clean_text(text)

    # ── DOCX ────────────────────────────────────────────────────────────────────
    if ext == "docx":
        text = _extract_docx(file_bytes)
        return _clean_text(text)

    # ── Images → Tesseract OCR ──────────────────────────────────────────────────
    if ext in {"png", "jpg", "jpeg", "tiff", "bmp", "webp"}:
        text = _ocr_image_bytes(file_bytes)
        return _clean_text(text)

    # ── PDF → pdfplumber first, OCR fallback ────────────────────────────────────
    if ext == "pdf":
        text = _extract_pdf(file_bytes)
        return _clean_text(text)

    return ""  # unsupported type — caller should handle


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """
    Clean extracted text by:
    - Replacing newlines with spaces
    - Removing extra whitespace
    - Keeping only alphanumeric and basic punctuation
    """
    import re
    
    # Replace newlines and tabs with spaces
    text = text.replace('\n', ' ').replace('\t', ' ').replace('\r', ' ')
    
    # Remove special symbols (keep letters, numbers, spaces, and basic punctuation)
    # Keep: letters, numbers, spaces, periods, commas, question marks, exclamation marks, hyphens, apostrophes
    text = re.sub(r'[^\w\s\.\,\?\!\-\'\"]', '', text)
    
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing spaces
    return text.strip()

def _extract_pdf(file_bytes: bytes) -> str:
    """
    Try pdfplumber for text-layer PDFs.
    If extracted text is too short (scanned/image PDF), fall back to OCR
    via PyMuPDF (page → image) + Tesseract.
    """
    text_parts = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)

    combined = "\n".join(text_parts).strip()

    # Heuristic: if we got very little text, treat as scanned PDF
    if len(combined) < 50:
        combined = _ocr_pdf_bytes(file_bytes)

    return combined


def _ocr_pdf_bytes(file_bytes: bytes) -> str:
    """
    Convert each PDF page to an image using PyMuPDF,
    then run Tesseract OCR on each page image.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        ocr_parts = []
        import tempfile

        for page_num in range(len(doc)):
            page = doc[page_num]

            # Render at 2x resolution for better OCR accuracy
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat)

            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Save to temp file and use subprocess directly
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                img.save(tmp.name)
                temp_path = tmp.name
            
            try:
                result = subprocess.run(
                    [TESSERACT_PATH, temp_path, 'stdout'],
                    capture_output=True,
                    text=True,
                    check=True
                )
                page_text = result.stdout.strip()
                ocr_parts.append(page_text)
            finally:
                os.unlink(temp_path)

        doc.close()
        return "\n".join(ocr_parts).strip()
    except Exception as e:
        print(f"PDF OCR Error: {type(e).__name__}: {e}")
        return f"[PDF OCR Error: {type(e).__name__}: {str(e)}]"


def _ocr_image_bytes(file_bytes: bytes) -> str:
    """Run Tesseract OCR directly on an image file."""
    try:
        img = Image.open(io.BytesIO(file_bytes))

        # Convert to RGB if needed (Tesseract doesn't handle RGBA/P well)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")

        # Save to temp file and use subprocess directly
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            img.save(tmp.name)
            temp_path = tmp.name
        
        try:
            result = subprocess.run(
                [TESSERACT_PATH, temp_path, 'stdout'],
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        finally:
            os.unlink(temp_path)
            
    except Exception as e:
        print(f"OCR Error: {type(e).__name__}: {e}")
        return f"[OCR Error: {type(e).__name__}: {str(e)}]"


def _extract_docx(file_bytes: bytes) -> str:
    """Extract paragraphs from a .docx file."""
    from docx import Document
    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())