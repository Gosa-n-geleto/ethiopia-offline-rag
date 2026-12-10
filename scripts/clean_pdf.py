import json
import re
import pymupdf

doc = pymupdf.open("data/raw/grade12_chemistry.pdf")

def extract_clean_page(page):
    h = page.rect.height
    # Get (x0, y0, x1, y1, word, block, line, word_no)
    words = page.get_text("words")
    # 1. Drop running headers/footers in top 55pt and bottom 45pt
    body = [w for w in words if w[1] > 55 and w[3] < (h - 45)]
    # Sort by vertical center, then left-to-right x0
    body.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))

    lines = []
    for w in body:
        ymid = (w[1] + w[3]) / 2.0
        if not lines or abs(ymid - lines[-1]["ymid"]) > 5.5:
            lines.append({"ymid": ymid, "words": [w]})
        else:
            lines[-1]["words"].append(w)

    clean_lines = []
    for line in lines:
        ws = sorted(line["words"], key=lambda w: w[0])
        parts = [ws[0][4]]
        for prev, curr in zip(ws, ws[1:]):
            gap = curr[0] - prev[2]
            if gap < 1.5:
                parts[-1] += curr[4]
            else:
                parts.append(curr[4])
        clean_lines.append(" ".join(parts))
    return "\n".join(clean_lines)

records = []
broken_after = 0
total_after = 0

for idx in range(10, 142):  # PDF pages 11 to 142 (Units 1 & 2)
    text = extract_clean_page(doc[idx])
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    total_after += len(lines)
    for l in lines:
        if re.fullmatch(r"[\d+\-−]+|[a-zA-Z]", l) and len(l) <= 3:
            broken_after += 1
    records.append({
        "doc_id": "grade12_chemistry",
        "unit": 1 if idx < 64 else 2,
        "pdf_page": idx + 1,
        "book_page": idx - 7,
        "text": text
    })

with open("data/processed/chem_u1_u2_clean.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Saved {len(records)} clean pages to data/processed/chem_u1_u2_clean.jsonl")
print(f"Total lines after cleaning: {total_after}")
print(f"Isolated fragment lines after cleaning: {broken_after} ({broken_after/total_after*100:.1f}%)")
print("\n=== CLEANED PDF PAGE 12 PREVIEW ===")
print(records[1]["text"][:1400])
