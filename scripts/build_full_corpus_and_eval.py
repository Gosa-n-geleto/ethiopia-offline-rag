import json
import re

with open("data/processed/chem_full_clean.jsonl", encoding="utf-8") as f:
    pages = [json.loads(line) for line in f]

ex_start_re = re.compile(r"^\s*(Review\s+Exercises?.*|Exercise\s+\d+\.\d+.*)\s*$", re.I)
sec_head_re = re.compile(r"^\s*(\d+\.\d+(?:\.\d+)?)\s+([A-Z].+)$")

lesson_pages = []
exercise_blocks = []

in_review = False
current_unit = 1
current_ex_title = None
current_ex_lines = []
current_ex_page = None

def flush_exercise():
    global current_ex_title, current_ex_lines, current_ex_page
    if current_ex_title and current_ex_lines:
        exercise_blocks.append({
            "unit": current_ex_page["unit"],
            "pdf_page": current_ex_page["pdf_page"],
            "book_page": current_ex_page["book_page"],
            "exercise_title": current_ex_title,
            "raw_text": "\n".join(current_ex_lines).strip()
        })
    current_ex_title = None
    current_ex_lines = []
    current_ex_page = None

for p in pages:
    if p["unit"] != current_unit:
        flush_exercise()
        in_review = False
        current_unit = p["unit"]

    lesson_lines = []
    for line in p["text"].splitlines():
        s = line.strip()
        if not s:
            continue

        m_ex = ex_start_re.match(s)
        if m_ex:
            flush_exercise()
            title = m_ex.group(1).strip()
            if "review" in title.lower():
                in_review = True
            current_ex_title = title
            current_ex_page = p
            continue

        if current_ex_title is not None:
            if not in_review and sec_head_re.match(s):
                flush_exercise()
                lesson_lines.append(line)
            else:
                current_ex_lines.append(line)
        else:
            if in_review:
                current_ex_title = f"Unit {p['unit']} Review Exercise"
                current_ex_page = p
                current_ex_lines.append(line)
            else:
                lesson_lines.append(line)

    if not in_review:
        flush_exercise()

    clean_lesson = "\n".join(lesson_lines).strip()
    if len(clean_lesson) > 40:
        lesson_pages.append({
            "doc_id": p["doc_id"],
            "unit": p["unit"],
            "pdf_page": p["pdf_page"],
            "book_page": p["book_page"],
            "text": clean_lesson
        })

flush_exercise()

# Build overlapping line-aware lesson chunks across Units 1-5
chunks = []
for page in lesson_pages:
    lines = [l.strip() for l in page["text"].splitlines() if l.strip()]
    current_section = f"Unit {page['unit']}"
    buf = []
    buf_len = 0

    for line in lines:
        m = sec_head_re.match(line)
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

# Parse individual numbered questions across all 5 units
questions = []
q_start_re = re.compile(r"^(\d{1,2})\.\s+(.+)$")

for block in exercise_blocks:
    curr_q = None
    is_review = "review" in block["exercise_title"].lower()
    for line in block["raw_text"].splitlines():
        s = line.strip()
        if not s:
            continue
        m = q_start_re.match(s)
        if m:
            if curr_q and len(curr_q["question"]) >= 25:
                questions.append(curr_q)
            curr_q = {
                "qid": f"u{block['unit']}_p{block['pdf_page']}_q{m.group(1)}",
                "unit": block["unit"],
                "exercise_title": block["exercise_title"],
                "exercise_pdf_page": block["pdf_page"],
                "is_review": is_review,
                "target_pdf_pages": [] if is_review else list(range(max(11, block["pdf_page"] - 2), block["pdf_page"] + 1)),
                "question": m.group(2)
            }
        elif curr_q is not None:
            curr_q["question"] += " " + s
    if curr_q and len(curr_q["question"]) >= 25:
        questions.append(curr_q)

with open("data/processed/chem_full_chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

with open("data/processed/chem_full_eval_questions.jsonl", "w", encoding="utf-8") as f:
    for q in questions:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

sec_qs = [q for q in questions if not q["is_review"]]
print(f"Full-book clean lesson pages (Units 1-5): {len(lesson_pages)}")
print(f"Full-book searchable chunks (Units 1-5):   {len(chunks)}")
print(f"Total parsed exercise questions:           {len(questions)} ({len(sec_qs)} section-linked, {len(questions)-len(sec_qs)} review)")
print("\n=== PER-UNIT BREAKDOWN ===")
for u in range(1, 6):
    u_ch = sum(1 for c in chunks if c["unit"] == u)
    u_sq = sum(1 for q in sec_qs if q["unit"] == u)
    u_rq = sum(1 for q in questions if q["unit"] == u and q["is_review"])
    print(f"  Unit {u}: {u_ch:>3} chunks | {u_sq:>2} section-linked questions | {u_rq:>2} review questions")
