import json
import os
import re
import time
import psutil
import pymupdf
from rank_bm25 import BM25Okapi

proc = psutil.Process(os.getpid())

with open("data/processed/chem_lessons.jsonl", encoding="utf-8") as f:
    clean_lessons = [json.loads(line) for line in f]

with open("data/processed/chem_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_eval_questions.jsonl", encoding="utf-8") as f:
    all_qs = [json.loads(line) for line in f]

eval_qs = [q for q in all_qs if q["target_pdf_pages"]]

# Build System A chunks from uncleaned PyMuPDF text (stripping exercise lines to avoid leakage)
doc = pymupdf.open("data/raw/grade12_chemistry.pdf")
ex_stop = re.compile(r"^\s*(Review\s+Exercise|Exercise\s+\d+\.\d+)", re.I)
raw_chunks = []
for p in clean_lessons:
    raw_txt = doc[p["pdf_page"] - 1].get_text("text")
    kept = []
    for line in raw_txt.splitlines():
        if ex_stop.match(line):
            break
        if line.strip():
            kept.append(line.strip())
    buf, buf_len = [], 0
    for line in kept:
        buf.append(line)
        buf_len += len(line) + 1
        if buf_len >= 800:
            raw_chunks.append({"pdf_page": p["pdf_page"], "text": "\n".join(buf)})
            buf, buf_len = buf[-2:], sum(len(x) + 1 for x in buf[-2:])
    if buf:
        raw_chunks.append({"pdf_page": p["pdf_page"], "text": "\n".join(buf)})

STOPWORDS = {
    "the", "of", "and", "to", "in", "a", "is", "are", "for", "that", "as",
    "with", "on", "by", "be", "an", "or", "at", "from", "this", "which",
    "what", "how", "calculate", "following", "each", "write", "explain"
}

def std_tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def chem_tokenize(text):
    t = text.lower()
    # Rejoin separated charge signs like "oh -" or "h3o +"
    t = re.sub(r"\b([a-z0-9]+)\s*([+-])\b", r"\1\2", t)
    raw_tokens = re.findall(r"[a-z0-9]+[+-]?|[+-]", t)
    tokens = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) == 0:
            continue
        tokens.append(tok)
        # Also index base formula without trailing charge for ion-to-acid matching
        if tok.endswith(("+", "-")) and len(tok) > 2:
            tokens.append(tok[:-1])
    return tokens

def evaluate_system(name, chunks, tokenizer):
    t0 = time.perf_counter()
    corpus_tokens = [tokenizer(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)
    build_ms = (time.perf_counter() - t0) * 1000

    r1 = r3 = r5 = 0
    mrr_sum = 0.0
    q_times = []

    for q in eval_qs:
        gold = set(q["target_pdf_pages"])
        qt0 = time.perf_counter()
        scores = bm25.get_scores(tokenizer(q["question"]))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]
        q_times.append((time.perf_counter() - qt0) * 1000)

        ranked_pages = [chunks[i]["pdf_page"] for i in ranked_idx]
        if ranked_pages[0] in gold:
            r1 += 1
        if any(p in gold for p in ranked_pages[:3]):
            r3 += 1
        if any(p in gold for p in ranked_pages[:5]):
            r5 += 1
        for rank, p in enumerate(ranked_pages, start=1):
            if p in gold:
                mrr_sum += 1.0 / rank
                break

    n = len(eval_qs)
    return {
        "system": name,
        "num_chunks": len(chunks),
        "recall_at_1": round(r1 / n * 100, 1),
        "recall_at_3": round(r3 / n * 100, 1),
        "recall_at_5": round(r5 / n * 100, 1),
        "mrr": round(mrr_sum / n, 3),
        "avg_query_ms": round(sum(q_times) / n, 2),
        "index_build_ms": round(build_ms, 1),
        "ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1)
    }

results = [
    evaluate_system("A: Raw PDF + Std BM25", raw_chunks, std_tokenize),
    evaluate_system("B: Clean PDF + Std BM25", clean_chunks, std_tokenize),
    evaluate_system("C: Clean PDF + Chem BM25", clean_chunks, chem_tokenize),
]

with open("results/bm25_ablation.json", "w", encoding="utf-8") as f:
    json.dump({"eval_count": len(eval_qs), "results": results}, f, indent=2)

print(f"\nEvaluated on {len(eval_qs)} section-linked Grade 12 Chemistry questions:\n")
print(f"{'System':<26} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7} {'ms/q':>7} {'RAM(MB)':>8}")
print("-" * 70)
for r in results:
    print(f"{r['system']:<26} {r['recall_at_1']:>5.1f}% {r['recall_at_3']:>5.1f}% {r['recall_at_5']:>5.1f}% {r['mrr']:>7.3f} {r['avg_query_ms']:>7.2f} {r['ram_mb']:>8.1f}")
