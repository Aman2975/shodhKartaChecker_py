# detector.py
import re
import time
import hashlib
import sqlite3
import numpy as np
import faiss
import nltk
from nltk.tokenize import sent_tokenize
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── Config ────────────────────────────────────────────────────────────────────
INDEX_PATH   = Path("index/faiss.index")
META_DB_PATH = Path("index/metadata.db")

FAISS_TOP_K    = 10
SHINGLE_SIZE   = 3
MIN_SENT_LEN   = 30
MAX_SENT_LEN   = 600
MAX_WORKERS    = 4      # parallel threads for scoring

THRESHOLD_HIGH   = 0.85
THRESHOLD_MEDIUM = 0.65
THRESHOLD_LOW    = 0.40

WEIGHTS = {
    "jaccard": 0.15,
    "hashing": 0.15,
    "sbert":   0.55,
    "bm25":    0.15,
}

model  = SentenceTransformer("all-MiniLM-L6-v2")
_index = None
_conn  = None


# ════════════════════════════════════════════════════════════════════════════
#  RESOURCE LOADER
# ════════════════════════════════════════════════════════════════════════════

def _load():
    global _index, _conn
    if _index is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_PATH}\n"
                f"Run: python indexer.py"
            )
        _index = faiss.read_index(str(INDEX_PATH))
        print(f"  ✓ FAISS — {_index.ntotal:,} sentences indexed")
    if _conn is None:
        if not META_DB_PATH.exists():
            raise FileNotFoundError(
                f"SQLite DB not found: {META_DB_PATH}\n"
                f"Run: python indexer.py"
            )
        _conn = sqlite3.connect(META_DB_PATH, check_same_thread=False)
        print(f"  ✓ SQLite connected")


# ════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING — identical to indexer.py
# ════════════════════════════════════════════════════════════════════════════

def preprocess(text: str) -> str:
    """
    MUST be identical to indexer.py preprocess().
    Any difference = vector mismatch = wrong results.
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ════════════════════════════════════════════════════════════════════════════
#  HEADING / NOISE DETECTION — identical to indexer.py
# ════════════════════════════════════════════════════════════════════════════

SKIP_PATTERNS = [
    r'^\s*(\d+\.)+\d*\s+\S',
    r'^\s*CHAPTER\s+[\dIVXivx]',
    r'^\s*[A-Z][A-Z\s\-]{4,50}$',
    r'^\s*\d+\.\s+[A-Z]',
    r'^\s*[IVX]+\.\s+[A-Z]',
    r'^\s*Table\s+\d+',
    r'^\s*Figure\s+\d+',
    r'^\s*Fig\.\s*\d+',
    r'^\s*\d+\s*$',
    r'^\s*References\s*$',
    r'^\s*Bibliography\s*$',
    r'^\s*Appendix\s*$',
    r'^\s*Abstract\s*$',
    r'^\s*Contents\s*$',
    r'^\s*Index\s*$',
]

SKIP_RE = re.compile(
    '|'.join(f'({p})' for p in SKIP_PATTERNS),
    re.MULTILINE
)


def is_heading_or_noise(line: str) -> bool:
    line = line.strip()
    if not line:
        return True
    if re.match(r'^\d+$', line):
        return True
    if re.match(r'^[\W\s]+$', line):
        return True
    if len(line) < MIN_SENT_LEN:
        return True
    if SKIP_RE.match(line):
        return True
    return False


# ════════════════════════════════════════════════════════════════════════════
#  SENTENCE SPLITTER — identical to indexer.py
# ════════════════════════════════════════════════════════════════════════════

def extract_sentences(text: str) -> list[str]:
    """
    Join PDF broken lines → split by sentence boundary → filter noise.
    MUST be identical to indexer.py extract_sentences().
    """
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)

    sentences = sent_tokenize(text)

    clean = []
    for sent in sentences:
        sent = sent.strip()
        if is_heading_or_noise(sent):
            continue
        if len(sent) > MAX_SENT_LEN:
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
#  PARALLEL — BATCH ENCODE ALL SENTENCES AT ONCE
# ════════════════════════════════════════════════════════════════════════════

def batch_encode(sentences: list[str]) -> np.ndarray:
    """
    Encode ALL input sentences in one SBERT call.
    Much faster than encoding one by one.

    Sequential : encode(s1) + encode(s2) + ... = N × 0.5s
    Batch      : encode([s1, s2, ...sN])       = 1 × 0.5s
    """
    if not sentences:
        return np.array([])

    clean_sentences = [preprocess(s) for s in sentences]

    vecs = model.encode(
        clean_sentences,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=64,          # process 64 at a time internally
    ).astype("float32")

    return vecs


# ════════════════════════════════════════════════════════════════════════════
#  PARALLEL — BATCH FAISS SEARCH
# ════════════════════════════════════════════════════════════════════════════

def batch_faiss_search(
    all_vecs: np.ndarray,
    top_k: int = FAISS_TOP_K
) -> tuple[np.ndarray, np.ndarray]:
    """
    Search ALL sentence vectors in one FAISS call.
    FAISS natively supports batch search — much faster than loop.

    Sequential: index.search(v1) + index.search(v2) + ...
    Batch     : index.search(all_vecs)  ← one call for all
    """
    _load()
    scores, indices = _index.search(all_vecs, top_k)
    return scores, indices


# ════════════════════════════════════════════════════════════════════════════
#  FETCH CANDIDATES FROM SQLITE
# ════════════════════════════════════════════════════════════════════════════

def fetch_candidates(indices: np.ndarray) -> list[list[dict]]:
    """
    Fetch matched sentences from SQLite for all FAISS results.
    Returns list of candidate lists — one per input sentence.
    """
    _load()

    # Collect all unique IDs needed
    all_ids    = set()
    id_matrix  = []

    for row_indices in indices:
        row_ids = [int(idx) for idx in row_indices if idx != -1]
        id_matrix.append(row_ids)
        all_ids.update(row_ids)

    if not all_ids:
        return [[] for _ in indices]

    # Fetch all in one SQL query
    placeholders = ",".join("?" * len(all_ids))
    rows = _conn.execute(
        f"""SELECT line_id, line_clean, line_text,
                   thesis_id, title, author,
                   university, year, chapter
            FROM lines
            WHERE line_id IN ({placeholders})""",
        list(all_ids)
    ).fetchall()

    # Build lookup dict
    row_lookup = {}
    for row in rows:
        row_lookup[row[0]] = {
            "line_id":    row[0],
            "line_clean": row[1],
            "line_text":  row[2],
            "thesis_id":  row[3],
            "title":      row[4] or "",
            "author":     row[5] or "",
            "university": row[6] or "",
            "year":       row[7] or "",
            "chapter":    row[8] or "",
        }

    # Build candidates per input sentence
    all_candidates = []
    for row_ids in id_matrix:
        candidates = []
        for lid in row_ids:
            if lid in row_lookup and row_lookup[lid]["line_clean"]:
                candidates.append(row_lookup[lid])
        all_candidates.append(candidates)

    return all_candidates


# ════════════════════════════════════════════════════════════════════════════
#  SCORING METHODS
# ════════════════════════════════════════════════════════════════════════════

# ── Jaccard ───────────────────────────────────────────────────────────────────

def get_shingles(text: str) -> set:
    words = text.split()
    if len(words) < SHINGLE_SIZE:
        return {text}
    return {
        " ".join(words[i: i + SHINGLE_SIZE])
        for i in range(len(words) - SHINGLE_SIZE + 1)
    }


def jaccard_score(a: str, b: str) -> float:
    sa, sb = get_shingles(a), get_shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ── Hashing ───────────────────────────────────────────────────────────────────

def get_hashes(text: str) -> set:
    words = text.split()
    if len(words) < SHINGLE_SIZE:
        return {hashlib.md5(text.encode()).hexdigest()}
    return {
        hashlib.md5(
            " ".join(words[i: i + SHINGLE_SIZE]).encode()
        ).hexdigest()
        for i in range(len(words) - SHINGLE_SIZE + 1)
    }


def hashing_score(a: str, b: str) -> float:
    ha, hb = get_hashes(a), get_hashes(b)
    if not ha or not hb:
        return 0.0
    return len(ha & hb) / len(ha | hb)


# ── BM25 ──────────────────────────────────────────────────────────────────────

def bm25_score(query: str, document: str, k1: float = 1.5, b: float = 0.75) -> float:
    """
    BM25 — Best Match 25.
    Scores how many query words appear in document
    with length normalization.

    Better than Jaccard for length mismatch:
    → Jaccard uses shingles (word groups) → 0% if no group matches
    → BM25 uses individual words → partial score always

    k1 = term frequency saturation (1.5 = standard)
    b  = length normalization      (0.75 = standard)
    """
    query_words = query.split()
    doc_words   = document.split()

    if not query_words or not doc_words:
        return 0.0

    doc_len     = len(doc_words)
    doc_counter = Counter(doc_words)
    score       = 0.0

    for word in query_words:
        if word not in doc_counter:
            continue

        tf = doc_counter[word]

        # BM25 term score
        numerator   = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_len / max(doc_len, 1)))
        score      += numerator / denominator

    # Normalize to 0-1
    max_possible = len(query_words) * (k1 + 1) / (1 + k1 * (1 - b + b))
    return min(score / max_possible, 1.0) if max_possible > 0 else 0.0


# ── SBERT cosine ─────────────────────────────────────────────────────────────

def sbert_score(a: str, b: str) -> float:
    vecs = model.encode(
        [a, b],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return float(max(0.0, min(1.0,
        cosine_similarity([vecs[0]], [vecs[1]])[0][0]
    )))


# ── Combined ──────────────────────────────────────────────────────────────────

def combined_score(
    j: float, h: float, s: float, bm: float
) -> float:
    return (
        j  * WEIGHTS["jaccard"] +
        h  * WEIGHTS["hashing"] +
        s  * WEIGHTS["sbert"]   +
        bm * WEIGHTS["bm25"]
    )


def score_label(score: float) -> str:
    if score >= THRESHOLD_HIGH:
        return "HIGH — likely plagiarism"
    elif score >= THRESHOLD_MEDIUM:
        return "MEDIUM — heavy paraphrasing"
    elif score >= THRESHOLD_LOW:
        return "LOW — needs review"
    return "SAFE — not plagiarized"


# ════════════════════════════════════════════════════════════════════════════
#  SCORE ONE SENTENCE AGAINST ALL CANDIDATES
# ════════════════════════════════════════════════════════════════════════════

def score_sentence(
    input_sent: str,
    candidates: list[dict]
) -> list[dict]:
    """
    Run all 4 methods on input sentence vs each candidate.
    Returns sorted list best match first.
    """
    clean_input = preprocess(input_sent)
    results     = []

    for c in candidates:
        corpus_clean = c["line_clean"]
        if not corpus_clean.strip():
            continue

        j  = jaccard_score(clean_input, corpus_clean)
        h  = hashing_score(clean_input, corpus_clean)
        s  = sbert_score(clean_input, corpus_clean)
        bm = bm25_score(clean_input, corpus_clean)
        sc = combined_score(j, h, s, bm)

        results.append({
            "jaccard":      round(j  * 100, 2),
            "hashing":      round(h  * 100, 2),
            "sbert":        round(s  * 100, 2),
            "bm25":         round(bm * 100, 2),
            "combined":     round(sc * 100, 2),
            "label":        score_label(sc),
            "matched_sent": c["line_text"],
            "thesis_id":    c["thesis_id"],
            "title":        c["title"],
            "author":       c["author"],
            "university":   c["university"],
            "year":         c["year"],
            "chapter":      c["chapter"],
        })

    results.sort(key=lambda x: x["combined"], reverse=True)
    return results


# ════════════════════════════════════════════════════════════════════════════
#  PARALLEL SCORING — score all sentences simultaneously
# ════════════════════════════════════════════════════════════════════════════

def score_one_sentence_task(args: tuple) -> tuple[int, list[dict]]:
    """
    Worker function for parallel scoring.
    Returns (sentence_index, scored_results)
    """
    sent_idx, input_sent, candidates = args
    scored = score_sentence(input_sent, candidates)
    return sent_idx, scored


def parallel_score_all(
    sentences:      list[str],
    all_candidates: list[list[dict]]
) -> list[list[dict]]:
    """
    Score all sentences against their candidates simultaneously
    using ThreadPoolExecutor.

    Sequential: score(s1) → score(s2) → score(s3)...
    Parallel  : score(s1) + score(s2) + score(s3) all at once
    """
    tasks   = [
        (i, sent, candidates)
        for i, (sent, candidates) in enumerate(
            zip(sentences, all_candidates)
        )
    ]
    results = [None] * len(sentences)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(score_one_sentence_task, task): task[0]
            for task in tasks
        }
        for future in as_completed(futures):
            sent_idx, scored = future.result()
            results[sent_idx] = scored

    return results


# ════════════════════════════════════════════════════════════════════════════
#  MAIN DETECTION PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def detect(text: str) -> dict:
    """
    Full parallel pipeline:

    Step 1 — extract sentences
    Step 2 — batch encode ALL sentences at once  (parallel)
    Step 3 — batch FAISS search ALL vectors      (parallel)
    Step 4 — batch SQLite fetch ALL candidates   (parallel)
    Step 5 — parallel score ALL sentences        (parallel)
    Step 6 — compile results + overall score
    """
    _load()
    start = time.time()

    # ── Step 1: extract sentences ─────────────────────────────────────────
    sentences = extract_sentences(text)

    if not sentences:
        return {
            "overall_score": 0.0,
            "matched_sents": 0,
            "total_sents":   0,
            "label":         "SAFE — not plagiarized",
            "sent_results":  [],
            "top_sources":   [],
            "stats":         {"sentences": 0, "time": 0}
        }

    print(f"\n{'='*55}")
    print(f"  Plagiarism Detection (Parallel + BM25)")
    print(f"{'='*55}")
    print(f"  Sentences   : {len(sentences)}")
    print(f"  Threads     : {MAX_WORKERS}")
    print(f"  FAISS top_k : {FAISS_TOP_K}")
    print(f"{'='*55}\n")

    # ── Step 2: batch encode ALL sentences at once ────────────────────────
    t1 = time.time()
    print("  [1/4] Batch encoding all sentences...")
    all_vecs = batch_encode(sentences)
    print(f"        ✓ Done in {round(time.time()-t1, 2)}s")

    # ── Step 3: batch FAISS search ALL vectors ────────────────────────────
    t2 = time.time()
    print("  [2/4] Batch FAISS search...")
    _, all_indices = batch_faiss_search(all_vecs, FAISS_TOP_K)
    print(f"        ✓ Done in {round(time.time()-t2, 2)}s")

    # ── Step 4: fetch ALL candidates from SQLite ──────────────────────────
    t3 = time.time()
    print("  [3/4] Fetching candidates from SQLite...")
    all_candidates = fetch_candidates(all_indices)
    print(f"        ✓ Done in {round(time.time()-t3, 2)}s")

    # ── Step 5: parallel score ALL sentences ──────────────────────────────
    t4 = time.time()
    print("  [4/4] Parallel scoring (Jaccard+Hashing+SBERT+BM25)...")
    all_scored = parallel_score_all(sentences, all_candidates)
    print(f"        ✓ Done in {round(time.time()-t4, 2)}s")

    # ── Step 6: compile results ───────────────────────────────────────────
    sent_results   = []
    source_tracker = {}
    matched        = 0

    for i, (sent, scored) in enumerate(zip(sentences, all_scored)):
        scored    = scored or []
        top_match = scored[0] if scored else None

        if top_match:
            sc = top_match["combined"]

            if sc >= THRESHOLD_LOW * 100:
                matched += 1

            tid = top_match["thesis_id"]
            if tid not in source_tracker or \
               sc > source_tracker[tid]["score"]:
                source_tracker[tid] = {
                    "score":      sc,
                    "title":      top_match["title"],
                    "author":     top_match["author"],
                    "university": top_match["university"],
                    "year":       top_match["year"],
                    "thesis_id":  tid,
                }

        sent_results.append({
            "sent_number": i + 1,
            "sent_text":   sent,
            "top_match":   top_match,
            "all_matches": scored,
        })

    overall = round(
        (matched / len(sentences)) * 100, 2
    ) if sentences else 0.0

    top_sources = sorted(
        source_tracker.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    elapsed = round(time.time() - start, 2)

    return {
        "overall_score": overall,
        "matched_sents": matched,
        "total_sents":   len(sentences),
        "label":         score_label(overall / 100),
        "sent_results":  sent_results,
        "top_sources":   top_sources,
        "stats": {
            "sentences": len(sentences),
            "time":      elapsed,
        }
    }


# ════════════════════════════════════════════════════════════════════════════
#  REPORT PRINTER
# ════════════════════════════════════════════════════════════════════════════

def print_report(result: dict):
    print("\n" + "=" * 60)
    print("  PLAGIARISM DETECTION REPORT")
    print("=" * 60)
    print(f"  Overall Score    : {result['overall_score']}%")
    print(f"  Verdict          : {result['label']}")
    print(
        f"  Matched          : {result['matched_sents']}"
        f"/{result['total_sents']} sentences"
    )
    print(f"  Time             : {result['stats']['time']}s")

    if result["top_sources"]:
        print("\n" + "-" * 60)
        print("  TOP MATCHING SOURCES")
        print("-" * 60)
        for i, src in enumerate(result["top_sources"][:5], 1):
            print(f"\n  [{i}] Score      : {src['score']}%")
            print(f"       Title      : {src['title'][:55]}")
            print(f"       Author     : {src['author']}")
            print(f"       University : {src['university']}")
            print(f"       Year       : {src['year']}")

    print("\n" + "-" * 60)
    print("  SENTENCE BY SENTENCE BREAKDOWN")
    print("-" * 60)

    for r in result["sent_results"]:
        top = r["top_match"]
        print(f"\n  Sent {r['sent_number']:03d}")
        print(f"  Input   : {r['sent_text'][:90]}")

        if not top:
            print(f"  Result  : No match found")
            continue

        print(f"  Score   : {top['combined']}%  →  {top['label']}")
        print(
            f"  Methods : Jaccard {top['jaccard']}%  |  "
            f"Hashing {top['hashing']}%  |  "
            f"SBERT {top['sbert']}%  |  "
            f"BM25 {top['bm25']}%"
        )
        print(f"  Source  : {top['title'][:55]}")
        print(f"  Author  : {top['author']}")
        print(f"  Chapter : {top['chapter']}")
        print(f"  Matched : {top['matched_sent'][:100]}")

    print("\n" + "=" * 60)


# ════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if not path.exists():
            print(f"File not found: {path}")
            sys.exit(1)
        text = path.read_text(encoding="utf-8", errors="ignore")
        print(f"  Input : {path} ({len(text):,} chars)")
    else:
        text = """
Since the basic techniques used to analyse the pepper
and jute/jute goods futures markets were identical, they are
explained here in detail. 
For hedges to
be neutral and effective, spread should exhibit
an algebraic decrease equal to the carrying cost
for the period concerned : in such a case, hedging
is equally effective for both long and short hedgers.
An algebraic decrease can be:-.

        """

    result = detect(text)
    print_report(result)