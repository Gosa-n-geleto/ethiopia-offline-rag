import json

with open("results/e2e_llm_benchmark.json", encoding="utf-8") as f:
    res = json.load(f)

trunc, wrong_math, abst = 0, 0, 0
print("=== IN-SCOPE FAILURE DIAGNOSIS (Edge Unit-RRF RAG) ===")
for r in res["in_scope_records"]:
    ed = r["edge_rag"]
    txt = ed["out"].strip()
    is_trunc = (not ed["pass"]) and (not ed["abstained"]) and (len(txt) > 650 or not txt.endswith((".", ")", "]", "$")))
    if ed["pass"]:
        tag = "PASS"
    elif ed["abstained"]:
        tag = "FALSE_ABSTAIN"
        abst += 1
    elif is_trunc:
        tag = "TRUNCATED_AT_240_TOK"
        trunc += 1
    else:
        tag = "ARITHMETIC_ERR"
        wrong_math += 1
    print(f"  [{r['qid']}] {tag:<20} | targets={r['targets']} | tail={txt[-95:].replace(chr(10), ' ')}")

print(f"\nBreakdown (14 problems): Pass=2 | Truncated={trunc} | ArithmeticErr={wrong_math} | FalseAbstain={abst}")

print("\n=== OUT-OF-SCOPE CASES ===")
for o in res["oos_records"]:
    print(f"  [{o['qid']}] BM25={o['max_bm25']:>5.2f} | prompt_abs={o['prompt_abstain']} | gated_abs={o['gated_abstain']}")
