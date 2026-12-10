import os, pymupdf

for root, _, files in os.walk("data/raw"):
    for fn in sorted(files):
        if not fn.endswith(".pdf"):
            continue
        fp = os.path.join(root, fn)
        rel = os.path.relpath(fp, "data/raw")
        mb = os.path.getsize(fp) / (1024 * 1024)
        try:
            doc = pymupdf.open(fp)
            n = len(doc)
            mid = [doc[i].get_text("text") for i in range(min(n, 20), min(n, 25))]
            avg_chars = int(sum(len(t.strip()) for t in mid) / max(1, len(mid)))
            print(f"{rel:38s} | {mb:5.1f} MB | pages={n:3d} | toc={len(doc.get_toc()):3d} | mid_chars={avg_chars}")
            doc.close()
        except Exception as e:
            print(f"{rel:38s} | ERROR: {e}")
