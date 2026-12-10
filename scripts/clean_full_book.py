import json
import re
import pymupdf

doc = pymupdf.open("data/raw/grade12_chemistry.pdf")
print(f"Total PDF pages: {len(doc)}")

# 1. Detect exact unit boundaries across the full textbook
unit_starts = {}
for idx in range(9, len(doc)):
    txt = doc[idx].get_text("text")
    for u in range(1, 6):
        if u not in unit_starts and re.search(rf"\bUNIT\s+{u}\b", txt):
            # Confirm it's the unit title page (contains unit title keywords, not just TOC)
            if idx >= 10:
                unit_starts[u] = idx + 1

print("Detected Unit start PDF pages:", unit_starts)

# End of Unit 5 (before Glossary / Appendix if present)
end_pdf_page = len(doc)
for idx in range(unit_starts.get(5, 240), len(doc)):
    txt = doc[idx].get_text("text")
    if re.search(r"^\s*(GLOSSARY|APPENDIX|INDEX|PERIODIC TABLE)\b", txt, re.M | re.I):
        end_pdf_page = idx
        break
print(f"Content ends at PDF page: {end_pdf_page}")

def get_unit(pdf_page):
    u_assigned = 1
    for u, start_p in sorted(unit_starts.items()):
        if pdf_page >= start_p:
            u_assigned = u
    return u_assigned

def extract_two_pass_page(page):
    h = page.rect.height
    words = page.get_text("words")
    body = [w for w in words if w[1] > 55 and w[3] < (h - 45)]
    if not body:
        return ""

    heights = sorted(w[3] - w[1] for w in body)
    med_h = heights[len(heights) // 2]

    primary = []
    scripts = []
    for w in body:
        wh = w[3] - w[1]
        txt = w[4].strip()
        if wh < 0.82 * med_h and len(txt) <= 4 and re.fullmatch(r"[\d+\-−=()a-zA-Z]+", txt):
            scripts.append(w)
        else:
            primary.append(w)

    primary.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    lines = []
    for w in primary:
        ymid = (w[1] + w[3]) / 2.0
        if not lines or abs(ymid - lines[-1]["ymid"]) > 5.5:
            lines.append({"ymid": ymid, "words": [w]})
        else:
            lines[-1]["words"].append(w)

    # Pass 2: Snap small-font subscripts/superscripts onto nearest primary line within 9.5 pt
    orphan_scripts = []
    for sw in scripts:
        symid = (sw[1] + sw[3]) / 2.0
        best_line = None
        best_dist = 9.6
        for line in lines:
            dist = abs(symid - line["ymid"])
            if dist < best_dist:
                best_dist = dist
                best_line = line
        if best_line is not None:
            best_line["words"].append(sw)
        else:
            orphan_scripts.append(sw)

    # Cluster any standalone small-font labels so zero text is dropped
    orphan_scripts.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    for sw in orphan_scripts:
        symid = (sw[1] + sw[3]) / 2.0
        if not lines or abs(symid - lines[-1]["ymid"]) > 5.5:
            lines.append({"ymid": symid, "words": [sw]})
        else:
            lines[-1]["words"].append(sw)

    lines.sort(key=lambda l: l["ymid"])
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

frag_re = re.compile(r"^([\d+\-−]+|[a-zA-Z])$")
raw_total = raw_broken = 0
clean_total = clean_broken = 0
records = []

start_p = unit_starts.get(1, 11)
for idx in range(start_p - 1, end_pdf_page):
    raw_lines = [l.strip() for l in doc[idx].get_text("text").splitlines() if l.strip()]
    raw_total += len(raw_lines)
    raw_broken += sum(1 for l in raw_lines if frag_re.match(l) and len(l) <= 3)

    clean_txt = extract_two_pass_page(doc[idx])
    clean_lines = [l.strip() for l in clean_txt.splitlines() if l.strip()]
    clean_total += len(clean_lines)
    clean_broken += sum(1 for l in clean_lines if frag_re.match(l) and len(l) <= 3)

    records.append({
        "doc_id": "grade12_chemistry",
        "unit": get_unit(idx + 1),
        "pdf_page": idx + 1,
        "book_page": idx - 7,
        "text": clean_txt
    })

with open("data/processed/chem_full_clean.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"\nSaved {len(records)} full-book pages (Units 1-5) -> data/processed/chem_full_clean.jsonl")
print(f"Raw PDF isolated fragments (Units 1-5):      {raw_broken} / {raw_total} ({raw_broken/raw_total*100:.2f}%)")
print(f"Two-Pass Stitcher fragments (Units 1-5):     {clean_broken} / {clean_total} ({clean_broken/clean_total*100:.2f}%)")
print("\n=== TWO-PASS CLEANED PDF PAGE 12 PREVIEW ===")
p12 = [r for r in records if r["pdf_page"] == 12][0]
print(p12["text"][:1100])
