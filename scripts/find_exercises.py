import json

with open("data/processed/chem_u1_u2_clean.jsonl", encoding="utf-8") as f:
    pages = [json.loads(line) for line in f]

exercise_pages = []
for p in pages:
    txt = p["text"]
    if "Review Exercise" in txt or "Exercise 1." in txt or "Exercise 2." in txt:
        exercise_pages.append(p)

print(f"Found {len(exercise_pages)} pages with exercises in Units 1-2:")
for p in exercise_pages:
    matches = [l for l in p["text"].splitlines() if "Exercise" in l][:2]
    print(f"  Unit {p['unit']} | PDF p.{p['pdf_page']} (Book p.{p['book_page']}): {matches}")
