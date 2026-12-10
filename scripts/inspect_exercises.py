import json
import re

with open("data/processed/chem_u1_u2_clean.jsonl", encoding="utf-8") as f:
    pages = [json.loads(line) for line in f]

print("=== ALL EXERCISE HEADINGS (CASE-INSENSITIVE) ===")
for p in pages:
    for line in p["text"].splitlines():
        s = line.strip()
        if len(s) < 50 and re.search(r"\bexercise\b", s, re.I):
            print(f"Unit {p['unit']} | PDF p.{p['pdf_page']}: {s}")

print("\n=== PREVIEW OF PDF PAGE 36 (EXERCISE 1.7) ===")
p36 = [p for p in pages if p["pdf_page"] == 36][0]
print(p36["text"][:1300])
