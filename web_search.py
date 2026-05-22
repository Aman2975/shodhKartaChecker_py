# web_search.py
import os
import re
import math
import asyncio
from collections import Counter
from groq import Groq
from duckduckgo_search import DDGS

# ── Groq client ──────────────────────────────────────────────────────────────
GROQ_API_KEY = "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"
groq_client = Groq(api_key=GROQ_API_KEY)


# ════════════════════════════════════════════════════════════════════════════
#  STEP 1 — CHUNKING
# ════════════════════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 5, overlap: int = 2) -> list[str]:
    """Split text into overlapping sentence-level chunks."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if not sentences:
        return []

    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(sentences), step):
        chunk = " ".join(sentences[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


# ════════════════════════════════════════════════════════════════════════════
#  STEP 2 — GROQ AI QUERY EXTRACTION  (runs first)
# ════════════════════════════════════════════════════════════════════════════

def extract_groq_query(chunk: str) -> str:
    """
    Send chunk directly to Groq.
    Groq reads the full chunk and generates the best search query.
    No TF-IDF keywords needed here — pure LLM understanding.
    """
    prompt = f"""You are a search query expert for a plagiarism detection system.

Read this text chunk carefully and generate ONE optimal web search query to find its original source online.

Text chunk:
\"\"\"{chunk}\"\"\"

Rules:
- Return ONLY the search query string, nothing else
- 5 to 9 words maximum
- Focus on the most unique, specific, and rare phrases in the text
- The query must be good enough to find the exact original source
- Do NOT add quotes, explanations, bullets, or any extra text"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=50,
        )
        query = response.choices[0].message.content.strip()
        query = re.sub(r'["\'\n]', '', query).strip()
        return query

    except Exception as e:
        print(f"  [Groq error] {e}")
        return ""


# ════════════════════════════════════════════════════════════════════════════
#  STEP 3 — TF-IDF KEYWORD EXTRACTION  (runs after Groq)
# ════════════════════════════════════════════════════════════════════════════

def compute_tfidf(chunks: list[str], top_n: int = 6) -> list[str]:
    """
    Compute TF-IDF across all chunks.
    Returns a single flat search query string made from top keywords.

    TF  = word count in chunk / total words in chunk
    IDF = log(total chunks / chunks containing word) + 1
    """
    tokenized = [chunk.lower().split() for chunk in chunks]
    total_chunks = len(tokenized)

    # IDF across all chunks
    doc_freq = Counter()
    for tokens in tokenized:
        for word in set(tokens):
            doc_freq[word] += 1

    idf = {
        word: math.log(total_chunks / (freq + 1)) + 1
        for word, freq in doc_freq.items()
    }

    # Aggregate TF-IDF scores across ALL chunks combined
    global_scores = Counter()
    for tokens in tokenized:
        total_words = len(tokens)
        if total_words == 0:
            continue
        tf = Counter(tokens)
        for word, count in tf.items():
            if len(word) > 3:  # skip very short words
                global_scores[word] += (count / total_words) * idf.get(word, 1)

    # Top N keywords globally
    top_keywords = [word for word, _ in global_scores.most_common(top_n)]
    return top_keywords


def build_tfidf_queries(chunks: list[str], keywords_per_query: int = 6) -> list[str]:
    """
    Build one TF-IDF search query per chunk using that chunk's own top keywords.
    This gives chunk-specific queries rather than one global query.
    """
    queries = []
    all_chunks_tokenized = [c.lower().split() for c in chunks]
    total_chunks = len(all_chunks_tokenized)

    # IDF across all chunks
    doc_freq = Counter()
    for tokens in all_chunks_tokenized:
        for word in set(tokens):
            doc_freq[word] += 1

    idf = {
        word: math.log(total_chunks / (freq + 1)) + 1
        for word, freq in doc_freq.items()
    }

    for tokens in all_chunks_tokenized:
        total_words = len(tokens)
        if total_words == 0:
            queries.append("")
            continue

        tf = Counter(tokens)
        scores = {
            word: (count / total_words) * idf.get(word, 1)
            for word, count in tf.items()
            if len(word) > 3
        }

        top_keywords = sorted(scores, key=scores.get, reverse=True)[:keywords_per_query]
        queries.append(" ".join(top_keywords))

    return queries


# ════════════════════════════════════════════════════════════════════════════
#  STEP 4 — WEB SEARCH  (parallel for all queries)
# ════════════════════════════════════════════════════════════════════════════

def search_query(query: str, max_results: int = 5) -> list[dict]:
    """Search DuckDuckGo for a single query. Returns list of results."""
    if not query.strip():
        return []
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            return [
                {
                    "title":   r.get("title", ""),
                    "url":     r.get("href", ""),
                    "snippet": r.get("body", ""),
                    "query":   query,
                }
                for r in results
                if r.get("href")
            ]
    except Exception as e:
        print(f"  [Search error for '{query}'] {e}")
        return []


async def search_all_parallel(queries: list[str], max_results: int = 5) -> list[list[dict]]:
    """Run ALL queries (Groq + TF-IDF) simultaneously in parallel."""
    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(None, search_query, query, max_results)
        for query in queries
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r if isinstance(r, list) else [] for r in results]


# ════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def run_web_search(
    text: str,
    max_chunks: int = 10,
    max_results_per_query: int = 5,
) -> dict:
    """
    Full pipeline:
      text
        → chunk
        → Groq query per chunk        (semantic understanding)
        → TF-IDF query per chunk      (statistical keywords)
        → search BOTH sets in parallel
        → merge + deduplicate all results
        → return every possible link

    Returns:
    {
        "chunks":         [...],
        "groq_queries":   [...],
        "tfidf_queries":  [...],
        "per_chunk":      [...],   # detailed per-chunk results
        "all_links":      [...],   # every unique URL found
        "total_found":    int,
    }
    """
    print("\n🔍 Web Search Pipeline Started")
    print("=" * 55)

    # ── Step 1: Chunk ────────────────────────────────────────────────────────
    print("\n[1/4] Chunking text...")
    chunks = chunk_text(text, chunk_size=5, overlap=2)
    if not chunks:
        print("  ⚠ No chunks — text too short.")
        return {"chunks": [], "groq_queries": [], "tfidf_queries": [],
                "per_chunk": [], "all_links": [], "total_found": 0}

    chunks = chunks[:max_chunks]
    print(f"  ✓ {len(chunks)} chunks created")

    # ── Step 2: Groq queries (one per chunk) ─────────────────────────────────
    print("\n[2/4] Extracting Groq AI queries...")
    groq_queries = []
    for i, chunk in enumerate(chunks):
        query = extract_groq_query(chunk)
        groq_queries.append(query)
        print(f"  Chunk {i+1} → \"{query}\"")

    # ── Step 3: TF-IDF queries (one per chunk) ───────────────────────────────
    print("\n[3/4] Building TF-IDF keyword queries...")
    tfidf_queries = build_tfidf_queries(chunks, keywords_per_query=6)
    for i, query in enumerate(tfidf_queries):
        print(f"  Chunk {i+1} → \"{query}\"")

    # ── Step 4: Search BOTH sets in parallel ─────────────────────────────────
    print(f"\n[4/4] Running {len(groq_queries) + len(tfidf_queries)} searches in parallel...")

    # Combine all queries into one flat list for parallel execution
    all_queries = groq_queries + tfidf_queries
    all_raw_results = asyncio.run(search_all_parallel(all_queries, max_results_per_query))

    # Split results back into groq and tfidf halves
    groq_results  = all_raw_results[:len(groq_queries)]
    tfidf_results = all_raw_results[len(groq_queries):]

    # ── Merge + deduplicate per chunk ─────────────────────────────────────────
    seen_urls = set()
    all_links = []
    per_chunk_output = []

    for i in range(len(chunks)):
        chunk_links = []

        # Collect from both groq and tfidf for this chunk
        combined = groq_results[i] + tfidf_results[i]

        for r in combined:
            url = r["url"]
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_links.append(url)
                chunk_links.append(r)

        per_chunk_output.append({
            "chunk_index":   i + 1,
            "chunk_preview": chunks[i][:120] + ("..." if len(chunks[i]) > 120 else ""),
            "groq_query":    groq_queries[i],
            "tfidf_query":   tfidf_queries[i],
            "links":         chunk_links,
            "link_count":    len(chunk_links),
        })

    print(f"\n✅ Done — {len(all_links)} unique URLs from {len(all_queries)} total queries")

    return {
        "chunks":        chunks,
        "groq_queries":  groq_queries,
        "tfidf_queries": tfidf_queries,
        "per_chunk":     per_chunk_output,
        "all_links":     all_links,
        "total_found":   len(all_links),
    }


# ════════════════════════════════════════════════════════════════════════════
#  QUICK TEST
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    sample_text = """
 The Cocos (Keeling) Islands (Pulu Kokos (Keeling)) are a group of islands in the Indian Ocean administered by Australia. People like to travel to the islands all the time. With unique wildlife, beaches and culture, it's a popular tourist destination. But when travelling to the islands, you may find that English is not everyone's first language. The main language is Cocos Malay. While the locals do speak English, it's always good to learn a few basic phrases before visiting. So, I've compiled a multilingual phrasebook of Cocos Malay phrases useful for travel. Enjoy! 
    """

    output = run_web_search(sample_text, max_chunks=3, max_results_per_query=5)

    # ── Print detailed results ────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("DETAILED RESULTS PER CHUNK")
    print("=" * 55)
    for chunk in output["per_chunk"]:
        print(f"\n── Chunk {chunk['chunk_index']} ──────────────────────────")
        print(f"Preview    : {chunk['chunk_preview']}")
        print(f"Groq query : {chunk['groq_query']}")
        print(f"TFIDF query: {chunk['tfidf_query']}")
        print(f"Links found: {chunk['link_count']}")
        for link in chunk["links"]:
            source = "🤖 Groq" if link["query"] == chunk["groq_query"] else "📊 TF-IDF"
            print(f"\n  {source}")
            print(f"  Title   : {link['title']}")
            print(f"  URL     : {link['url']}")
            print(f"  Snippet : {link['snippet'][:120]}...")

    print("\n" + "=" * 55)
    print(f"ALL UNIQUE LINKS ({output['total_found']} total)")
    print("=" * 55)
    for i, url in enumerate(output["all_links"], 1):
        print(f"  {i:02d}. {url}")