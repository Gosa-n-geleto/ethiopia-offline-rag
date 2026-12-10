import json, re

with open("data/processed/e2e_exam_cases.json", encoding="utf-8") as f:
    raw = json.load(f)
cases = raw["in_scope"]
print("Keys in case[0]:", list(cases[0].keys()))
for i, c in enumerate(cases[:5], 1):
    q_snip = (c.get("question") or c.get("query") or "")[:75]
    ans_fields = {k: v for k, v in c.items() if k not in ("context", "retrieved_context", "passages")}
    print(f"Case {i:02d}: {ans_fields}")

with open("results/pillar3_calc_eval.json", encoding="utf-8") as f:
    p3 = json.load(f)

def extract_nums(txt):
    out = []
    for m in re.finditer(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+|\s*[xX\*]\s*10\^?[-+]?\d+)?", str(txt)):
        s = re.sub(r"[xX\*]10\^?", "e", m.group(0).replace(" ", ""))
        try:
            out.append(float(s))
        except Exception:
            pass
    return out

passed = 0
for r, c in zip(p3["cases"], cases):
    exp_txt = " ".join(str(c.get(k, "")) for k in ("expected", "answer", "expected_answer", "ground_truth", "solution", "gold"))
    exp_nums = extract_nums(exp_txt)
    cand_nums = extract_nums(r["final_answer"]) + ([float(r["calc_val"])] if r["calc_val"] is not None else [])
    ok = False
    if exp_nums:
        t = exp_nums[-1]
        ok = any(abs(v - t) / max(abs(t), 1e-9) <= 0.08 or abs(v - t) <= 0.08 for v in cand_nums)
    elif exp_txt.strip():
        ok = any(w.lower() in r["final_answer"].lower() for w in re.findall(r"[A-Za-z]{5,}", exp_txt)[:3])
    r["passed"] = ok
    if ok:
        passed += 1
    print(f"[{r['id'] if isinstance(r['id'], str) else f"{r['id']:02d}"}] regrade={str(ok):5s} | calc_val={r['calc_val']} | exp_nums={exp_nums[-2:]} | ans={r['final_answer'][:85]!r}")

p3["passed"] = passed
p3["pass_rate_pct"] = round(100.0 * passed / max(1, len(cases)), 1)
with open("results/pillar3_calc_eval.json", "w", encoding="utf-8") as f:
    json.dump(p3, f, indent=2)
print(f"=== RE-GRADED PILLAR 3: {passed}/{len(cases)} ({p3['pass_rate_pct']}%) | Peak RAM={p3['llm_peak_rss_mb']} MB ===")

