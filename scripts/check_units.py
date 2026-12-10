import pymupdf
import re

doc = pymupdf.open("data/raw/grade12_chemistry.pdf")

for idx in range(8, 160):
    txt = doc[idx].get_text("text")
    for marker in ["UNIT 1", "UNIT 2", "UNIT 3"]:
        if marker in txt:
            print(f"Found {marker} on PDF page {idx + 1}")

broken_lines = 0
total_lines = 0
examples = []

for idx in range(10, 143):
    lines = [l.strip() for l in doc[idx].get_text("text").splitlines() if l.strip()]
    total_lines += len(lines)
    for i, line in enumerate(lines):
        if re.fullmatch(r"[\d+\-−]+|[a-zA-Z]", line) and len(line) <= 3:
            broken_lines += 1
            if len(examples) < 6 and i > 0 and i + 1 < len(lines):
                examples.append(f"PDF p.{idx+1}: '{lines[i-1]}' -> [{line}] -> '{lines[i+1]}'")

print(f"\nTotal non-empty lines in Units 1-2: {total_lines}")
print(f"Isolated formula/subscript fragment lines: {broken_lines} ({broken_lines/total_lines*100:.1f}%)")
print("\nExamples of broken formulas:")
for ex in examples:
    print(" ", ex)
