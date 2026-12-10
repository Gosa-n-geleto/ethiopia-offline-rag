import json
import re

with open("data/processed/chem_lessons.jsonl", encoding="utf-8") as f:
    lessons = [json.loads(line) for line in f]

chunks = []
sec_re = re.compile(r"^(\d+\.\d+(?:\.\d+)?)\s+(.+)$")

for page in lessons:
    lines = [l.strip() for l in page["text"].splitlines() if l.strip()]
    current_section = f"Unit {page['unit']}"
    buf = []
    buf_len = 0

    for line in lines:
        m = sec_re.match(line)
        if m:
            current_section = f"{m.group(1)} {m.group(2)}"
        buf.append(line)
        buf_len += len(line) + 1

        if buf_len >= 800:
            chunks.append({
                "chunk_id": f"u{page['unit']}_p{page['pdf_page']}_c{len(chunks)+1}",
                "unit": page["unit"],
                "pdf_page": page["pdf_page"],
                "book_page": page["book_page"],
                "section": current_section,
                "text": "\n".join(buf)
            })
            overlap = []
            ov_len = 0
            for prev_line in reversed(buf):
                if ov_len + len(prev_line) > 160 and overlap:
                    break
                overlap.insert(0, prev_line)
                ov_len += len(prev_line) + 1
            buf = overlap
            buf_len = ov_len

    if buf and (not chunks or buf_len > 160):
        chunks.append({
            "chunk_id": f"u{page['unit']}_p{page['pdf_page']}_c{len(chunks)+1}",
            "unit": page["unit"],
            "pdf_page": page["pdf_page"],
            "book_page": page["book_page"],
            "section": current_section,
            "text": "\n".join(buf)
        })

with open("data/processed/chem_chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

with open("data/processed/chem_exercises_raw.jsonl", encoding="utf-8") as f:
    ex_blocks = [json.loads(line) for line in f]

questions = []
q_start_re = re.compile(r"^(\d{1,2})\.\s+(.+)$")

for block in ex_blocks:
    curr_q = None
    for line in block["raw_text"].splitlines():
        s = line.strip()
        if not s:
            continue
        m = q_start_re.match(s)
        if m:
            if curr_q and len(curr_q["question"]) >= 25:
                questions.append(curr_q)
            is_review = "review" in block["exercise_title"].lower()
            curr_q = {
                "qid": f"u{block['unit']}_p{block['pdf_page']}_q{m.group(1)}",
                "unit": block["unit"],
                "exercise_title": block["exercise_title"],
                "exercise_pdf_page": block["pdf_page"],
                "target_pdf_pages": [] if is_review else list(range(max(11, block["pdf_page"] - 2), block["pdf_page"] + 1)),
                "question": m.group(2)
            }
        elif curr_q is not None:
            curr_q["question"] += " " + s

    if curr_q and len(curr_q["question"]) >= 25:
        questions.append(curr_q)

with open("data/processed/chem_eval_questions.jsonl", "w", encoding="utf-8") as f:
    for q in questions:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

section_qs = [q for q in questions if q["target_pdf_pages"]]
print(f"Built {len(chunks)} overlapping lesson chunks -> data/processed/chem_chunks.jsonl")
print(f"Parsed {len(questions)} total questions ({len(section_qs)} section-linked with gold page windows)")
print("\n=== SAMPLE QUESTIONS ===")
for q in section_qs[:4]:
    print(f"  [{q['qid']}] (Gold pages {q['target_pdf_pages']}): {q['question'][:120]}...")
