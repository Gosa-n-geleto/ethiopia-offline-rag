import json, os

for fn in sorted(os.listdir("results")):
    fp = os.path.join("results", fn)
    if not fn.endswith(".json") or os.path.getsize(fp) == 0:
        continue
    with open(fp, encoding="utf-8") as f:
        d = json.load(f)
    print(f"=== {fn} ===")
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("in_scope_records", "oos_records", "cases"):
                print(f"  {k}: <{len(v)} items>")
            else:
                print(f"  {k}: {v}")
    else:
        print(f"  len={len(d)}")
