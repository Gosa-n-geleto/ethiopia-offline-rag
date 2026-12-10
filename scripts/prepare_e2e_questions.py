import json, re

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    qs = [json.loads(line) for line in f]

trim_re = re.compile(
    r"\s+(?:The main difference between .+? summarized in the following table|\d+\.\d+\s+At the end of this section|Activity\s+\d+\.\d+).*$",
    re.I,
)
for q in qs:
    q["question"] = trim_re.sub("", q["question"]).strip()

with open("data/processed/chem_full_eval_questions.jsonl", "w", encoding="utf-8") as f:
    for q in qs:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

sec_qs = [q for q in qs if not q["is_review"]]
num_pat = re.compile(r"\b(calculate|determine|what is the ph|what would be the ph|how many|mass|volume|molarity|concentration|emf|potential|percentage)\b", re.I)
quant_qs = [q for q in sec_qs if num_pat.search(q["question"]) and re.search(r"\d", q["question"])]

print(f"Total clean section-linked questions: {len(sec_qs)} | Quantitative with numbers: {len(quant_qs)}\n")
for q in quant_qs:
    print(f"[{q['qid']}] (U{q['unit']}, p.{q['exercise_pdf_page']}) {q['question']}")
