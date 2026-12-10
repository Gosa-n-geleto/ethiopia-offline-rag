import os, pymupdf

base = os.path.expandvars(r"%USERPROFILE%\Downloads\Telegram Desktop")
candidates = [
    "G12-Biology-TG-2023-web.pdf",
    "MATHEMATICS.pdf",
    "Mathematics (2).pdf",
    "4_5976336796408094124 (1).pdf",
]
for name in candidates:
    fp = os.path.join(base, name)
    if not os.path.exists(fp):
        continue
    doc = pymupdf.open(fp)
    sample = " ".join(doc[i].get_text("text")[:200].replace("\n", " ") for i in range(min(3, len(doc))))
    print(f"=== {name} | pages={len(doc)} ===")
    print(sample[:360])
    doc.close()
