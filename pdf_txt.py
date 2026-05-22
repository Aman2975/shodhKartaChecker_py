# pdf_to_txt.py
import re
import json
import shutil
import pdfplumber
import pytesseract
import fitz
from PIL import Image
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
CORPUS_ROOT    = Path("thesis")
OUTPUT_ROOT    = Path("corpus_txt_v1")
TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Only process PDFs whose filename contains these keywords (case-insensitive)
INCLUDE_KEYWORDS = {
    "chapter", "conclusion", "abstract",
    "introduction", "methodology", "results",
    "discussion", "literature", "review"
}

OCR_FALLBACK_THRESHOLD = 50

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ════════════════════════════════════════════════════════════════════════════
#  FILTER
# ════════════════════════════════════════════════════════════════════════════

def should_include(filename: str) -> bool:
    """
    Only include PDFs whose filename contains at least one
    of the INCLUDE_KEYWORDS (case-insensitive).
    """
    name_lower = filename.lower()
    return any(keyword in name_lower for keyword in INCLUDE_KEYWORDS)


# ════════════════════════════════════════════════════════════════════════════
#  TEXT EXTRACTION
# ════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Remove noise and normalize whitespace."""
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'^\s+$', '', text, flags=re.MULTILINE)
    return text.strip()


def extract_with_pdfplumber(pdf_path: Path) -> str:
    """Extract text using pdfplumber for text-based PDFs."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
        return "\n\n".join(pages)
    except Exception as e:
        print(f"      [pdfplumber error] {e}")
        return ""


def extract_with_ocr(pdf_path: Path) -> str:
    """OCR fallback using PyMuPDF + Tesseract for scanned PDFs."""
    try:
        doc   = fitz.open(str(pdf_path))
        pages = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            mat  = fitz.Matrix(2.0, 2.0)
            pix  = page.get_pixmap(matrix=mat)
            img  = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            page_text = pytesseract.image_to_string(img, lang="eng")
            if page_text.strip():
                pages.append(page_text)
        doc.close()
        return "\n\n".join(pages)
    except pytesseract.TesseractNotFoundError:
        print("      [OCR error] Tesseract not found — check TESSERACT_PATH")
        return ""
    except Exception as e:
        print(f"      [OCR error] {e}")
        return ""


def extract_text(pdf_path: Path) -> tuple[str, str]:
    """
    Smart extraction pipeline:
    1. Try pdfplumber first
    2. If text too short → scanned PDF → fallback to OCR
    Returns (cleaned_text, method_used)
    """
    text = extract_with_pdfplumber(pdf_path)

    if len(text.strip()) >= OCR_FALLBACK_THRESHOLD:
        return clean_text(text), "pdfplumber"

    print(f"      [OCR fallback] {pdf_path.name}")
    text = extract_with_ocr(pdf_path)
    return clean_text(text), "ocr"


# ════════════════════════════════════════════════════════════════════════════
#  METADATA
# ════════════════════════════════════════════════════════════════════════════

def read_metadata(thesis_folder: Path) -> dict:
    """
    Read metadata.json — handles flat keys and Dublin Core
    style keys used by Shodhganga.
    """
    defaults = {
        "thesis_id":  thesis_folder.name,
        "title":      thesis_folder.name,
        "author":     "Unknown",
        "university": "Unknown",
        "year":       "",
        "subject":    "",
        "guide":      "",
        "keywords":   "",
        "abstract":   "",
        "language":   "English",
    }

    meta_path = thesis_folder / "metadata.json"
    if not meta_path.exists():
        print("      [metadata] metadata.json not found — using defaults")
        return defaults

    try:
        data = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore"))

        def get(*keys):
            for k in keys:
                val = data.get(k, "")
                if val and str(val).strip():
                    return str(val).strip()
            return ""

        defaults["title"]      = get("title", "dc.title", "Title")
        defaults["author"]     = get("author", "dc.creator", "Author",
                                     "contributor.author", "dc.contributor.author")
        defaults["university"] = get("university", "dc.publisher", "Publisher",
                                     "publisher", "institution")
        defaults["year"]       = get("year", "dc.date", "Date", "date",
                                     "dc.date.issued")
        defaults["subject"]    = get("subject", "dc.subject", "Subject")
        defaults["guide"]      = get("guide", "dc.contributor", "advisor",
                                     "dc.contributor.advisor", "supervisor")
        defaults["keywords"]   = get("keywords", "dc.description.keywords", "keyword")
        defaults["abstract"]   = get("abstract", "dc.description.abstract", "description")
        defaults["language"]   = get("language", "dc.language", "Language")

    except json.JSONDecodeError as e:
        print(f"      [metadata] JSON parse error: {e}")
    except Exception as e:
        print(f"      [metadata] Unexpected error: {e}")

    return defaults


def write_metadata_txt(meta: dict, output_path: Path):
    """Write parsed metadata as a clean readable TXT file."""
    lines = [
        "=" * 60,
        "THESIS METADATA",
        "=" * 60,
        f"thesis_id  : {meta['thesis_id']}",
        f"title      : {meta['title']}",
        f"author     : {meta['author']}",
        f"university : {meta['university']}",
        f"year       : {meta['year']}",
        f"subject    : {meta['subject']}",
        f"guide      : {meta['guide']}",
        f"keywords   : {meta['keywords']}",
        f"language   : {meta['language']}",
        "=" * 60,
        "ABSTRACT",
        "=" * 60,
        meta.get("abstract", "No abstract available."),
        "=" * 60,
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


# ════════════════════════════════════════════════════════════════════════════
#  THESIS CONVERTER
# ════════════════════════════════════════════════════════════════════════════

def convert_thesis(thesis_folder: Path, output_thesis_dir: Path) -> dict:
    """
    Convert one thesis folder → output TXT folder.

    Output structure per thesis:
    corpus_txt/thesis_001/
    ├── metadata.json           ← original JSON copied
    ├── metadata.txt            ← parsed readable metadata
    ├── 05_abstract.txt
    ├── 07_introduction.txt
    ├── 08_chapter 1.txt
    ├── 10_chapter 3.txt
    ├── 14_conclusion.txt
    └── conversion_log.txt
    """
    output_thesis_dir.mkdir(parents=True, exist_ok=True)

    # ── Read + write metadata ─────────────────────────────────────────────
    meta = read_metadata(thesis_folder)

    src_json = thesis_folder / "metadata.json"
    if src_json.exists():
        shutil.copy2(src_json, output_thesis_dir / "metadata.json")

    write_metadata_txt(meta, output_thesis_dir / "metadata.txt")

    # ── Process PDFs ──────────────────────────────────────────────────────
    pdfs = sorted(thesis_folder.glob("*.pdf"))

    log_lines = [
        "=" * 60,
        "CONVERSION LOG",
        "=" * 60,
        f"thesis_id  : {meta['thesis_id']}",
        f"title      : {meta['title']}",
        f"author     : {meta['author']}",
        f"total pdfs : {len(pdfs)}",
        "-" * 60,
    ]

    stats = {
        "total":   len(pdfs),
        "indexed": 0,
        "skipped": 0,
        "failed":  0,
        "ocr":     0,
    }

    for pdf_path in pdfs:

        # ── Keyword-based filter ──────────────────────────────────────────
        if not should_include(pdf_path.name):
            log_lines.append(f"  SKIP : {pdf_path.name}")
            stats["skipped"] += 1
            continue

        print(f"    → {pdf_path.name}")

        # ── Extract text ──────────────────────────────────────────────────
        text, method = extract_text(pdf_path)

        if not text:
            log_lines.append(
                f"  FAIL : {pdf_path.name:<40} — no text extracted"
            )
            stats["failed"] += 1
            print(f"      ⚠ No text extracted")
            continue

        # ── Save TXT ──────────────────────────────────────────────────────
        out_txt = output_thesis_dir / (pdf_path.stem + ".txt")
        out_txt.write_text(text, encoding="utf-8")

        if method == "ocr":
            stats["ocr"] += 1

        word_count = len(text.split())
        log_lines.append(
            f"  OK   [{method:>10}] : {pdf_path.name:<35} "
            f"→ {word_count:>7,} words"
        )
        stats["indexed"] += 1
        print(f"      ✓ {method} | {word_count:,} words")

    # ── Write log ─────────────────────────────────────────────────────────
    log_lines += [
        "-" * 60,
        f"  indexed  : {stats['indexed']}",
        f"  skipped  : {stats['skipped']}",
        f"  failed   : {stats['failed']}",
        f"  ocr used : {stats['ocr']}",
        "=" * 60,
    ]
    (output_thesis_dir / "conversion_log.txt").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )

    return stats


# ════════════════════════════════════════════════════════════════════════════
#  MAIN — CONVERT ALL
# ════════════════════════════════════════════════════════════════════════════

def convert_all():
    thesis_folders = sorted([f for f in CORPUS_ROOT.iterdir() if f.is_dir()])

    print(f"\n{'='*55}")
    print(f"  PDF → TXT Converter")
    print(f"{'='*55}")
    print(f"  Corpus root   : {CORPUS_ROOT}")
    print(f"  Output root   : {OUTPUT_ROOT}")
    print(f"  Theses found  : {len(thesis_folders)}")
    print(f"  Keywords      : {sorted(INCLUDE_KEYWORDS)}")
    print(f"{'='*55}\n")

    total = {"theses": 0, "indexed": 0,
             "skipped": 0, "failed": 0, "ocr": 0}

    for t_idx, thesis_folder in enumerate(thesis_folders):
        output_thesis_dir = OUTPUT_ROOT / thesis_folder.name

        # Resume support — skip if already fully converted
        if (output_thesis_dir / "conversion_log.txt").exists():
            print(f"[{t_idx+1:04d}] DONE (skip) : {thesis_folder.name}")
            continue

        print(f"\n[{t_idx+1:04d}/{len(thesis_folders)}] {thesis_folder.name}")

        try:
            stats = convert_thesis(thesis_folder, output_thesis_dir)
        except Exception as e:
            print(f"  ✗ Thesis failed entirely: {e}")
            continue

        total["theses"]  += 1
        total["indexed"] += stats["indexed"]
        total["skipped"] += stats["skipped"]
        total["failed"]  += stats["failed"]
        total["ocr"]     += stats["ocr"]

        print(
            f"  ✓ done — "
            f"indexed:{stats['indexed']} | "
            f"skipped:{stats['skipped']} | "
            f"failed:{stats['failed']} | "
            f"ocr:{stats['ocr']}"
        )

    print(f"\n{'='*55}")
    print(f"  CONVERSION COMPLETE")
    print(f"{'='*55}")
    print(f"  Theses processed : {total['theses']}")
    print(f"  PDFs indexed     : {total['indexed']:,}")
    print(f"  PDFs skipped     : {total['skipped']:,}")
    print(f"  PDFs failed      : {total['failed']:,}")
    print(f"  OCR used         : {total['ocr']:,}")
    print(f"  Output           : {OUTPUT_ROOT}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    convert_all()