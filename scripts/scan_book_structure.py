import os, re, pymupdf

books = [
    "data/raw/grade12_biology.pdf",
    "data/raw/grade12_mathematics.pdf",
    "data/raw/grade12_english.pdf",
    "data/raw/grade12_ict.pdf",
]

pat_unit = re.compile(r"^\s*(unit\s+\d+.*)", re.I)
pat_sec = re.compile(r"^\s*(\d+\.\d+\.?\s+\S.{2,60})")
pat_ex = re.compile(r"^\s*((?:review\s+)?exercise[s]?|review\s+questions|self[- ]?test|unit\s+assessment|check\s+your\s+understanding).*", re.I)

for fp in books:
    doc = pymupdf.open(fp)
    units, secs, exs = [], [], []
    for pno in range(len(doc)):
        for ln in doc[pno].get_text("text").splitlines():
            s = ln.strip()
            if not s or len(s) > 90:
                continue
            if pat_unit.match(s) and len(units) < 12:
                units.append((pno + 1, s[:65]))
            elif pat_sec.match(s) and len(secs) < 10:
                secs.append((pno + 1, s[:65]))
            elif pat_ex.match(s) and len(exs) < 10:
                exs.append((pno + 1, s[:65]))
    print(f"=== {os.path.basename(fp)} ({len(doc)} pages) ===")
    print("  UNITS:", units[:8])
    print("  SECS :", secs[:6])
    print("  EXS  :", exs[:6])
    doc.close()

print("=== EXISTING SCRIPTS ===")
print(sorted(os.listdir("scripts")))
