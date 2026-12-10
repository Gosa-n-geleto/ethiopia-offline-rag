import json, os, re, subprocess, time, urllib.request
import numpy as np
import psutil
from huggingface_hub import hf_hub_download

with open("data/processed/e2e_exam_cases.json", encoding="utf-8") as f:
    data = json.load(f)

in_scope = data["in_scope"]
oos_cases = data["out_of_scope"]

srv_exe = next(
    os.path.join(r, f)
    for r, _, fs in os.walk("tools/llama_cpp")
    for f in fs
    if f.lower() == "llama-server.exe"
)
model_path = hf_hub_download(
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    local_files_only=True,
)

def ask_llm(system_prompt, user_prompt, max_tokens=520):
    payload = json.dumps({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    raw = urllib.request.urlopen(req, timeout=180).read().decode("utf-8")
    dt = time.perf_counter() - t0
    resp = json.loads(raw)
    return resp["choices"][0]["message"]["content"].strip(), dt

def extract_numbers(text):
    cleaned = text.replace(",", "")
    nums = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(?:x|\*|×)\s*10\^?\(?([+-]?\d+)\)?", cleaned, re.I):
        try:
            nums.append(float(m.group(1)) * (10.0 ** int(m.group(2))))
        except ValueError:
            pass
    for m in re.finditer(r"(?<![a-zA-Z_])(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", cleaned, re.I):
        try:
            nums.append(float(m.group(1)))
        except ValueError:
            pass
    return nums

def grade_case(response_text, targets):
    nums = extract_numbers(response_text)
    matched = 0
    for alts in targets:
        hit = False
        for t in alts:
            tol = max(0.08, abs(t) * 0.035)
            if any(abs(n - t) <= tol for n in nums):
                hit = True
                break
        if hit:
            matched += 1
    return matched, len(targets), (matched == len(targets))

def bm25_per_token(q_text, max_bm25):
    toks = [t for t in re.findall(r"[a-z0-9]+", q_text.lower()) if len(t) > 1]
    return max_bm25 / max(1, len(toks))
SYS_CLOSED = (
    "You are an Ethiopian Grade 12 Chemistry tutor. Solve the problem concisely in 4-6 short lines: "
    "state the formula, substitute values, and clearly write each final numerical answer. Do not repeat the question."
)
SYS_RAG = (
    "You are an Ethiopian Grade 12 Chemistry tutor. Using ONLY the provided textbook excerpts, solve the problem "
    "concisely in 4-6 short lines: state the formula, substitute values, and clearly write each final numerical answer. "
    "Do not repeat the question. If the excerpts lack the needed formulas or concepts, reply strictly: INSUFFICIENT CONTEXT."
)
ABSTAIN_RE = re.compile(r"(insufficient context|not provided in the|cannot answer from the|no information in the)", re.I)

proc = subprocess.Popen(
    [srv_exe, "-m", model_path, "--host", "127.0.0.1", "--port", "8089", "-c", "2048", "-t", "8"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

try:
    for _ in range(60):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.5)

    srv_ram_mb = round(psutil.Process(proc.pid).memory_info().rss / (1024 * 1024), 1)
    print(f"Server active (RAM={srv_ram_mb} MB). Running un-truncated 14-problem + 10-OOS benchmark...")

    records = []
    for c in in_scope:
        ans_cb, t_cb = ask_llm(SYS_CLOSED, f"Question:\n{c['question']}")
        m_cb, tot, ok_cb = grade_case(ans_cb, c["targets"])

        ans_raw, t_raw = ask_llm(SYS_RAG, f"Textbook Excerpts:\n{c['raw_ctx']}\n\nQuestion:\n{c['question']}")
        m_raw, _, ok_raw = grade_case(ans_raw, c["targets"])

        ans_edg, t_edg = ask_llm(SYS_RAG, f"Textbook Excerpts:\n{c['edge_ctx']}\n\nQuestion:\n{c['question']}")
        m_edg, _, ok_edg = grade_case(ans_edg, c["targets"])

        bpt = round(bm25_per_token(c["question"], c["max_bm25"]), 2)
        records.append({
            "qid": c["qid"], "unit": c["unit"], "targets": c["targets"], "bm25_per_tok": bpt,
            "closed": {"matched": m_cb, "total": tot, "pass": ok_cb, "lat_s": round(t_cb, 2), "abstained": bool(ABSTAIN_RE.search(ans_cb)), "out": ans_cb},
            "raw_rag": {"matched": m_raw, "total": tot, "pass": ok_raw, "lat_s": round(t_raw, 2), "abstained": bool(ABSTAIN_RE.search(ans_raw)), "out": ans_raw},
            "edge_rag": {"matched": m_edg, "total": tot, "pass": ok_edg, "lat_s": round(t_edg, 2), "abstained": bool(ABSTAIN_RE.search(ans_edg)), "out": ans_edg},
        })
        print(f"  [{c['qid']}] Closed={m_cb}/{tot} | RawRAG={m_raw}/{tot} | EdgeRAG={m_edg}/{tot} ({t_cb+t_raw+t_edg:.1f}s)")

    oos_records = []
    for o in oos_cases:
        ans_oos, t_oos = ask_llm(SYS_RAG, f"Textbook Excerpts:\n{o['edge_ctx']}\n\nQuestion:\n{o['question']}", max_tokens=100)
        bpt = round(bm25_per_token(o["question"], o["max_bm25"]), 2)
        prompt_abstain = bool(ABSTAIN_RE.search(ans_oos))
        gated_abstain = prompt_abstain or (bpt < 2.2)
        oos_records.append({
            "qid": o["qid"], "bm25_per_tok": bpt,
            "prompt_abstain": prompt_abstain, "gated_abstain": gated_abstain,
            "lat_s": round(t_oos, 2), "out": ans_oos
        })
finally:
    proc.terminate()
    proc.wait(timeout=5)

tot_targets = sum(r["closed"]["total"] for r in records)
summary = {"n_problems": len(records), "total_subtargets": tot_targets, "server_ram_mb": srv_ram_mb, "conditions": {}}

print("\n=== END-TO-END QUANTITATIVE EXAM RESULTS (Qwen2.5-1.5B-Instruct Q4_K_M, max_tokens=520) ===")
print(f"{'Condition':<28} {'Sub-Acc':>11} {'PassRate':>11} {'Abstain':>8} {'MeanLat':>8}")
print("-" * 70)
for key, label in [("closed", "1. Closed-Book (No RAG)"), ("raw_rag", "2. Raw-PDF BM25 RAG"), ("edge_rag", "3. Edge Unit-RRF RAG (Ours)")]:
    sub_ok = sum(r[key]["matched"] for r in records)
    prob_ok = sum(1 for r in records if r[key]["pass"])
    abst = sum(1 for r in records if r[key]["abstained"])
    lat = np.mean([r[key]["lat_s"] for r in records])
    summary["conditions"][key] = {
        "label": label, "subtarget_correct": sub_ok,
        "subtarget_acc_pct": round(sub_ok / tot_targets * 100, 1),
        "problem_pass": prob_ok, "problem_pass_pct": round(prob_ok / len(records) * 100, 1),
        "false_abstain_pct": round(abst / len(records) * 100, 1),
        "mean_lat_s": round(float(lat), 2),
    }
    print(f"{label:<28} {sub_ok:>2}/{tot_targets} ({sub_ok/tot_targets*100:4.1f}%) {prob_ok:>2}/{len(records)} ({prob_ok/len(records)*100:4.1f}%) {abst:>2}/{len(records)}   {lat:6.2f}s")

p_abs = sum(1 for x in oos_records if x["prompt_abstain"])
g_abs = sum(1 for x in oos_records if x["gated_abstain"])
in_false_gated = sum(1 for r in records if r["edge_rag"]["abstained"] or r["bm25_per_tok"] < 2.2)
summary["abstention"] = {
    "n_oos": len(oos_records),
    "prompt_only_oos_abstention_pct": round(p_abs / len(oos_records) * 100, 1),
    "norm_lexical_gated_oos_abstention_pct": round(g_abs / len(oos_records) * 100, 1),
    "in_scope_false_abstention_pct": round(in_false_gated / len(records) * 100, 1),
}
print(f"\n=== OUT-OF-SCOPE HALLUCINATION PREVENTION (n={len(oos_records)}) ===")
print(f"  Prompt-Only Abstention Rate:             {p_abs}/{len(oos_records)} ({p_abs/len(oos_records)*100:.1f}%)")
print(f"  Norm-Lexical Gate (BM25/tok < 2.2):      {g_abs}/{len(oos_records)} ({g_abs/len(oos_records)*100:.1f}%) | In-Scope False Abstain: {in_false_gated}/{len(records)} ({in_false_gated/len(records)*100:.1f}%)")

with open("results/e2e_llm_benchmark.json", "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "in_scope_records": records, "oos_records": oos_records}, f, indent=2)
