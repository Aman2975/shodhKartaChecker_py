# indexer.py
import re
import json
import sqlite3
import numpy as np
import faiss
import nltk
from nltk.tokenize import sent_tokenize
from pathlib import Path
from sentence_transformers import SentenceTransformer

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── Config ────────────────────────────────────────────────────────────────────
CORPUS_TXT   = Path("corpus_txt_v1")
INDEX_PATH   = Path("index/faiss.index")
META_DB_PATH = Path("index/metadata.db")
BATCH_SIZE   = 512
MIN_SENT_LEN = 30
MAX_SENT_LEN = 600
DIMENSION    = 384

model = SentenceTransformer("all-MiniLM-L6-v2")


# ════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING  — must be identical in indexer + detector
# ════════════════════════════════════════════════════════════════════════════

def preprocess(text: str) -> str:
    """
    Lowercase + remove special chars + normalize spaces.
    Applied to every sentence before embedding.
    MUST be identical in detector.py.
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ════════════════════════════════════════════════════════════════════════════
#  HEADING / NOISE DETECTION
# ════════════════════════════════════════════════════════════════════════════

SKIP_PATTERNS = [
    r'^\s*(\d+\.)+\d*\s+\S',           # 1.1 / 1.2.3 numbered sections
    r'^\s*CHAPTER\s+[\dIVXivx]',        # CHAPTER 1
    r'^\s*[A-Z][A-Z\s\-]{4,50}$',      # ALL CAPS SHORT LINE
    r'^\s*\d+\.\s+[A-Z]',              # 1. Title
    r'^\s*[IVX]+\.\s+[A-Z]',           # Roman numerals I. II.
    r'^\s*Table\s+\d+',                # Table 1
    r'^\s*Figure\s+\d+',               # Figure 1
    r'^\s*Fig\.\s*\d+',                # Fig. 1
    r'^\s*\d+\s*$',                    # standalone numbers
    r'^\s*References\s*$',             # References heading
    r'^\s*Bibliography\s*$',           # Bibliography heading
    r'^\s*Appendix\s*$',               # Appendix heading
    r'^\s*Abstract\s*$',               # Abstract heading
    r'^\s*Contents\s*$',               # Contents heading
    r'^\s*Index\s*$',                  # Index heading
]

SKIP_RE = re.compile(
    '|'.join(f'({p})' for p in SKIP_PATTERNS),
    re.MULTILINE
)


def is_heading_or_noise(line: str) -> bool:
    """Return True if line should be skipped."""
    line = line.strip()
    if not line:
        return True
    if re.match(r'^\d+$', line):        # page number
        return True
    if re.match(r'^[\W\s]+$', line):    # only symbols
        return True
    if len(line) < MIN_SENT_LEN:        # too short
        return True
    if SKIP_RE.match(line):             # heading pattern
        return True
    return False


# ════════════════════════════════════════════════════════════════════════════
#  SENTENCE EXTRACTOR
#  Joins PDF-broken lines then splits by sentence boundary
# ════════════════════════════════════════════════════════════════════════════

def extract_sentences(text: str) -> list[str]:
    """
    Step 1 — join PDF-broken lines (single \n → space)
    Step 2 — split into sentences using NLTK sent_tokenize
    Step 3 — filter headings, noise, short/long sentences

    Why sentences not lines:
      PDF extracts break sentences at visual line endings (\n)
      One logical sentence spans multiple \n lines
      Sentence = complete meaningful unit for SBERT embedding
    """
    # Join PDF broken lines
    # Single newline = line wrap in PDF → join with space
    # Double newline = real paragraph break → keep as separator
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)   # non-printable

    # Split into sentences
    sentences = sent_tokenize(text)

    clean = []
    for sent in sentences:
        sent = sent.strip()

        # Skip headings and noise
        if is_heading_or_noise(sent):
            continue

        # Skip too long (OCR garbage — merged lines)
        if len(sent) > MAX_SENT_LEN:
            # Try to sub-split at sentence boundaries
            sub = sent_tokenize(sent)
            for s in sub:
                s = s.strip()
                if MIN_SENT_LEN <= len(s) <= MAX_SENT_LEN \
                   and not is_heading_or_noise(s):
                    clean.append(s)
            continue

        clean.append(sent)

    return clean


# ════════════════════════════════════════════════════════════════════════════
#  METADATA READER
# ════════════════════════════════════════════════════════════════════════════

def read_metadata(thesis_dir: Path) -> dict:
    """Read metadata.txt or metadata.json from thesis folder."""
    defaults = {
        "thesis_id":  thesis_dir.name,
        "title":      thesis_dir.name,
        "author":     "Unknown",
        "university": "Unknown",
        "year":       "",
        "subject":    "",
    }

    # Try metadata.txt first
    txt_path = thesis_dir / "metadata.txt"
    if txt_path.exists():
        try:
            lines = txt_path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
            for line in lines:
                if ":" not in line:
                    continue
                key, _, val = line.partition(":")
                key = key.strip().lower().replace(" ", "_")
                val = val.strip()
                if key in defaults and val:
                    defaults[key] = val
            return defaults
        except Exception:
            pass

    # Fallback to metadata.json
    json_path = thesis_dir / "metadata.json"
    if json_path.exists():
        try:
            data = json.loads(
                json_path.read_text(encoding="utf-8", errors="ignore")
            )

            def get(*keys):
                for k in keys:
                    v = data.get(k, "")
                    if v:
                        return str(v).strip()
                return ""

            defaults["title"]      = get("title", "dc.title", "Title")
            defaults["author"]     = get(
                "author", "dc.creator", "Author",
                "contributor.author", "dc.contributor.author"
            )
            defaults["university"] = get(
                "university", "dc.publisher",
                "Publisher", "publisher", "institution"
            )
            defaults["year"]       = get(
                "year", "dc.date", "Date",
                "date", "dc.date.issued"
            )
            defaults["subject"]    = get(
                "subject", "dc.subject", "Subject"
            )
        except Exception:
            pass

    return defaults


# ════════════════════════════════════════════════════════════════════════════
#  DATABASE SETUP
# ════════════════════════════════════════════════════════════════════════════

def setup_db(conn: sqlite3.Connection):
    """Create table and indexes if not exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS lines (
            line_id     INTEGER PRIMARY KEY,
            thesis_id   TEXT    NOT NULL,
            title       TEXT,
            author      TEXT,
            university  TEXT,
            year        TEXT,
            subject     TEXT,
            chapter     TEXT,
            line_text   TEXT,
            line_clean  TEXT
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_thesis  ON lines(thesis_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chapter ON lines(chapter)"
    )
    conn.commit()
    print("  ✓ DB schema ready")


def thesis_indexed(conn: sqlite3.Connection, thesis_id: str) -> bool:
    """Check if thesis already indexed."""
    count = conn.execute(
        "SELECT COUNT(*) FROM lines WHERE thesis_id = ?",
        (thesis_id,)
    ).fetchone()[0]
    return count > 0


# ════════════════════════════════════════════════════════════════════════════
#  MAIN INDEXER
# ════════════════════════════════════════════════════════════════════════════

def build_index():
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(META_DB_PATH)
    setup_db(conn)

    # Get current line count for resume support
    existing = conn.execute(
        "SELECT COUNT(*) FROM lines"
    ).fetchone()[0]
    line_id  = existing

    print(f"\n{'='*55}")
    print(f"  SENTENCE-LEVEL INDEXER")
    print(f"{'='*55}")
    print(f"  Corpus     : {CORPUS_TXT}")
    print(f"  Index      : {INDEX_PATH}")
    print(f"  DB         : {META_DB_PATH}")
    print(f"  Existing   : {existing:,} sentences indexed")
    print(f"{'='*55}\n")

    # Load or create FAISS
    if INDEX_PATH.exists() and existing > 0:
        print("  Loading existing FAISS index...")
        index = faiss.read_index(str(INDEX_PATH))
        print(f"  ✓ Loaded — {index.ntotal:,} vectors")
    else:
        print("  Creating new FAISS IndexFlatIP...")
        index = faiss.IndexFlatIP(DIMENSION)

    thesis_dirs = sorted([
        d for d in CORPUS_TXT.iterdir() if d.is_dir()
    ])
    print(f"\n  Thesis folders : {len(thesis_dirs)}\n")

    total_new = 0

    for t_idx, thesis_dir in enumerate(thesis_dirs):
        thesis_id = thesis_dir.name

        # Skip already indexed thesis
        if thesis_indexed(conn, thesis_id):
            print(f"  [{t_idx+1:04d}] SKIP : {thesis_id}")
            continue

        meta = read_metadata(thesis_dir)

        print(f"\n  [{t_idx+1:04d}/{len(thesis_dirs)}] {thesis_id}")
        print(f"    Title  : {meta['title'][:50]}")
        print(f"    Author : {meta['author']}")

        # Collect all TXT files for this thesis
        txt_files = sorted([
            f for f in thesis_dir.glob("*.txt")
            if f.name not in {"metadata.txt", "conversion_log.txt"}
        ])

        if not txt_files:
            print(f"    ⚠ No TXT files found")
            continue

        thesis_sentences = []   # clean text for embedding
        thesis_meta      = []   # metadata per sentence

        for txt_path in txt_files:
            # Clean chapter name
            chapter = re.sub(r'\.txt$', '', txt_path.name)
            chapter = re.sub(r'pdf$', '', chapter).strip()

            raw_text = txt_path.read_text(
                encoding="utf-8", errors="ignore"
            )
            if not raw_text.strip():
                continue

            # Extract sentences
            sentences = extract_sentences(raw_text)
            print(f"    {txt_path.name:<38} → {len(sentences):>4} sentences")

            for sent in sentences:
                clean = preprocess(sent)
                if not clean:
                    continue

                thesis_sentences.append(clean)
                thesis_meta.append({
                    "thesis_id":  thesis_id,
                    "title":      meta["title"],
                    "author":     meta["author"],
                    "university": meta["university"],
                    "year":       meta["year"],
                    "subject":    meta["subject"],
                    "chapter":    chapter,
                    "line_text":  sent,     # original sentence
                    "line_clean": clean,    # preprocessed
                })

        if not thesis_sentences:
            print(f"    ⚠ No sentences extracted")
            continue

        # Embed + insert in batches
        for i in range(0, len(thesis_sentences), BATCH_SIZE):
            batch_texts = thesis_sentences[i: i + BATCH_SIZE]
            batch_metas = thesis_meta[i: i + BATCH_SIZE]

            # Embed batch
            vecs = model.encode(
                batch_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=64,
            ).astype("float32")

            # Add to FAISS
            index.add(vecs)

            # Insert into SQLite
            rows = []
            for j, m in enumerate(batch_metas):
                rows.append((
                    line_id + i + j,
                    m["thesis_id"],
                    m["title"],
                    m["author"],
                    m["university"],
                    m["year"],
                    m["subject"],
                    m["chapter"],
                    m["line_text"],
                    m["line_clean"],
                ))

            conn.executemany(
                """INSERT OR IGNORE INTO lines
                   (line_id, thesis_id, title, author,
                    university, year, subject, chapter,
                    line_text, line_clean)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                rows
            )
            conn.commit()

        line_id   += len(thesis_sentences)
        total_new += len(thesis_sentences)

        print(f"    ✓ {len(thesis_sentences):,} sentences "
              f"| total: {line_id:,}")

        # Save checkpoint every 50 theses
        if (t_idx + 1) % 50 == 0:
            print(f"\n  💾 Checkpoint — saving index...")
            faiss.write_index(index, str(INDEX_PATH))
            print(f"  ✓ Saved\n")

    # Final save
    faiss.write_index(index, str(INDEX_PATH))
    conn.close()

    print(f"\n{'='*55}")
    print(f"  ✅ INDEXING COMPLETE")
    print(f"{'='*55}")
    print(f"  New sentences  : {total_new:,}")
    print(f"  Total sentences: {line_id:,}")
    print(f"  FAISS vectors  : {index.ntotal:,}")
    print(f"  Index saved    : {INDEX_PATH}")
    print(f"  DB saved       : {META_DB_PATH}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    build_index()