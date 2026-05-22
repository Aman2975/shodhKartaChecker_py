# preprocess.py
import re
import nltk
from nltk.tokenize import sent_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def preprocess(text: str) -> dict:
    """
    Minimal preprocessing:
    - Remove URLs, emails, extra whitespace, non-printable chars
    - Lowercase
    - Remove unwanted punctuation/symbols
    - Split into sentences
    """
    if not text or not text.strip():
        return {"sentences": [], "word_count": 0, "sentence_count": 0}

    # Step 1 — remove noise
    text = re.sub(r'https?://\S+|www\.\S+', '', text)   # URLs
    text = re.sub(r'\S+@\S+', '', text)                  # emails
    text = re.sub(r'[^\x20-\x7E]', '', text)             # non-printable chars
    text = re.sub(r'\n+', ' ', text)                     # newlines → space
    text = re.sub(r'\s+', ' ', text).strip()             # normalize spaces

    # Step 2 — sentence tokenize (before lowercasing so NLTK works better)
    sentences = sent_tokenize(text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    # Step 3 — lowercase + remove unwanted symbols (keep only words and spaces)
    cleaned = []
    for s in sentences:
        s = s.lower()
        s = re.sub(r'[^a-z0-9\s]', '', s)   # remove everything except letters, digits, spaces
        s = re.sub(r'\s+', ' ', s).strip()
        if s:
            cleaned.append(s)

    return {
        "sentences":      cleaned,
        "word_count":     sum(len(s.split()) for s in cleaned),
        "sentence_count": len(cleaned),
    }


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = """
    Plagiarism is the act of using someone else's work! Without giving proper credit.
    Visit https://example.com or email test@gmail.com for more info.
    Students must ALWAYS cite their sources correctly... Right?
    """

    result = preprocess(sample)

    print(f"Word count     : {result['word_count']}")
    print(f"Sentence count : {result['sentence_count']}")
    print()
    for i, s in enumerate(result["sentences"]):
        print(f"[{i}] {s}")