import json
import re

with open("data/processed/chem_u1_u2_clean.jsonl", encoding="utf-8") as f:
    pages = [json.loads(line) for line in f]

lesson_pages = []
exercise_blocks = []

ex_start_re = re.compile(r"^\s*(Review\s+Exercise.*|Exercise\s+\d+\.\d+.*)\s*$", re.I)
sec_head_re = re.compile(r"^\s*\d+\.\d+(\.\d+)?\s+[A-Z]")

in_review = False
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
    # End-of-unit review sections sit at PDF pp. 61-64 (Unit 1) and 136-142 (Unit 2)
    if p["pdf_page"] in (61, 136):
        in_review = True
    elif p["pdf_page"] == 65:
        flush_exercise()
        in_review = False

    lesson_lines = []
    for line in p["text"].splitlines():
        s = line.strip()
        if not s:
            continue
        m_ex = ex_start_re.match(s)
        if m_ex:
            flush_exercise()
            current_ex_title = m_ex.group(1).strip()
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

with open("data/processed/chem_lessons.jsonl", "w", encoding="utf-8") as f:
    for r in lesson_pages:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open("data/processed/chem_exercises_raw.jsonl", "w", encoding="utf-8") as f:
    for r in exercise_blocks:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Saved {len(lesson_pages)} clean lesson pages -> data/processed/chem_lessons.jsonl")
print(f"Extracted {len(exercise_blocks)} exercise blocks -> data/processed/chem_exercises_raw.jsonl")
print("\n=== EXTRACTED EXERCISE BLOCKS ===")
for b in exercise_blocks:
    print(f"  Unit {b['unit']} | PDF p.{b['pdf_page']} (Book p.{b['book_page']}): {b['exercise_title']} ({len(b['raw_text'])} chars)")
