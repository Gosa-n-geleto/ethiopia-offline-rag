import json
import re
from rank_bm25 import BM25Okapi

with open("data/processed/chem_chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

with open("data/processed/chem_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if q["target_pdf_pages"]]

STOPWORDS = {
    "the", "of", "and", "to", "in", "a", "is", "are", "for", "that", "as",
    "with", "on", "by", "be", "an", "or", "at", "from", "this", "which",
    "what", "how", "calculate", "following", "each", "write", "explain"
}

def chem_tokenize(text):
    t = text.lower()
    t = re.sub(r"\b([a-z0-9]+)\s*([+-])\b", r"\1\2", t)
    raw_tokens = re.findall(r"[a-z0-9]+[+-]?|[+-]", t)
    tokens = []
    for tok in raw_tokens:
        if tok in STOPWORDS or not tok:
            continue
        tokens.append(tok)
        if tok.endswith(("+", "-")) and len(tok) > 2:
            tokens.append(tok[:-1])
    return tokens

bm25 = BM25Okapi([chem_tokenize(c["text"]) for c in chunks])

misses = []
for q in eval_qs:
    gold = set(q["target_pdf_pages"])
    scores = bm25.get_scores(chem_tokenize(q["question"]))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]
    top3_pages = [chunks[i]["pdf_page"] for i in ranked[:3]]
    if not any(p in gold for p in top3_pages):
        misses.append({
            "qid": q["qid"],
            "gold_pages": q["target_pdf_pages"],
            "top3_retrieved": [
                {
                    "pdf_page": chunks[i]["pdf_page"],
                    "section": chunks[i]["section"],
                    "score": round(float(scores[i]), 2),
                    "snippet": chunks[i]["text"][:110].replace("\n", " ")
                }
                for i in ranked[:3]
            ],
            "question": q["question"]
        })

with open("results/error_analysis.json", "w", encoding="utf-8") as f:
    json.dump({"total_eval": len(eval_qs), "top3_misses": len(misses), "cases": misses}, f, indent=2)

print(f"Top-3 Misses: {len(misses)} / {len(eval_qs)} questions\n")
for m in misses[:8]:
    top1 = m["top3_retrieved"][0]
    print(f"[{m['qid']}] Gold={m['gold_pages']} | Got p.{top1['pdf_page']} ({top1['section'][:28]})")
    print(f"   Q: {m['question'][:115]}...")
