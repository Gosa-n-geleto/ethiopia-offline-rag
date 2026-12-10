import re, pymupdf

def scan(path, start_p=10):
    doc = pymupdf.open(path)
    units, secs, exs, ex_snips = [], [], [], []
    for pno in range(start_p, len(doc)):
        lines = [ln.strip() for ln in doc[pno].get_text("text").splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            if len(ln) < 75 and re.search(r"\bunit\s+(?:[1-6]|one|two|three|four|five|six)\b", ln, re.I):
                if len(units) < 12:
                    units.append((pno + 1, ln))
            if len(ln) < 75 and re.match(r"^\d+\.\d+", ln):
                if len(secs) < 12:
                    secs.append((pno + 1, ln))
            if len(ln) < 75 and re.search(r"(?:review\s+question|review\s+exercise|self[- ]?assessment|unit\s+review|exercise\s+\d)", ln, re.I):
                if len(exs) < 10:
                    exs.append((pno + 1, ln))
                if len(ex_snips) < 2 and pno > start_p + 15:
                    ex_snips.append((pno + 1, lines[i:i+10]))
    doc.close()
    print(f"=== {path} ===")
    print("  UNITS:", units[:10])
    print("  SECS :", secs[:10])
    print("  EXS  :", exs[:8])
    for pg, sn in ex_snips:
        print(f"  EX_SNIP p.{pg}:", sn[:8])

scan("data/raw/grade12_chemistry.pdf")
scan("data/raw/grade12_mathematics.pdf")
scan("data/raw/grade12_biology.pdf")
