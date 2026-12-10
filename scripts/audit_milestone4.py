import glob, importlib.util, json, os

print("matplotlib installed:", importlib.util.find_spec("matplotlib") is not None)

search_roots = [
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Desktop"),
    "data",
]
found_pdfs = []
for root in search_roots:
    if os.path.isdir(root):
        for r, _, fs in os.walk(root):
            for fn in fs:
                if fn.lower().endswith(".pdf") and any(k in fn.lower() for k in ("phys", "grade12", "grade_12", "g12", "ethiopia")):
                    found_pdfs.append(os.path.join(r, fn))

print("Candidate textbook PDFs found on disk:")
for p in sorted(set(found_pdfs)):
    print(" ", p)

print("\nSaved benchmark files in results/:")
for fn in sorted(os.listdir("results")):
    fp = os.path.join("results", fn)
    with open(fp, encoding="utf-8") as f:
        obj = json.load(f)
    print(f"  {fn}: keys={list(obj.keys())}")
