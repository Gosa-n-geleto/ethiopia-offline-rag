import ast, json, math, operator, os, re, subprocess, time, urllib.request
import numpy as np
import psutil
from huggingface_hub import hf_hub_download

with open("data/processed/e2e_exam_cases.json", encoding="utf-8") as f:
    raw_cases = json.load(f)
in_scope = raw_cases["in_scope"]

srv_exe = next(
    os.path.join(r, f)
    for r, _, fs in os.walk("tools/llama_cpp")
    for f in fs if f.lower() == "llama-server.exe"
)
model_path = hf_hub_download(
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    local_files_only=True,
)

# AST-restricted safe math evaluator (zero arbitrary code execution)
SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos, ast.Mod: operator.mod,
}
SAFE_FUNCS = {
    "log10": math.log10, "log": math.log, "ln": math.log, "sqrt": math.sqrt,
    "exp": math.exp, "abs": abs, "pow": pow, "round": round,
}
SAFE_CONSTS = {"pi": math.pi, "e": math.e}

def safe_eval_expr(expr):
    expr = expr.strip().replace("^", "**").replace("×", "*").replace("−", "-")
    expr = re.sub(r"\bmath\.", "", expr)
    node = ast.parse(expr, mode="eval").body
    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in SAFE_CONSTS:
            return SAFE_CONSTS[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS:
            return SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS:
            return SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in SAFE_FUNCS:
            return float(SAFE_FUNCS[n.func.id](*[_eval(a) for a in n.args]))
        raise ValueError("Unsupported AST node")
    return _eval(node)

def ask_llm(sys_p, usr_p, max_tokens=360):
    payload = json.dumps({
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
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
    nums = []
    for m in re.finditer(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+|\s*[xX\*]\s*10\^?[-+]?\d+)?", text):
        s = m.group(0).replace(" ", "")
        s = re.sub(r"[xX\*]10\^?", "e", s)
        try:
            nums.append(float(s))
        except Exception:
            pass
    return nums

def grade_case(case, final_text, calc_val):
    # Support numeric or keyword grading depending on case schema
    target_num = None
    for k in ("expected_value", "gold_value", "answer_num", "target_num", "expected_num"):
        if k in case and case[k] is not None:
            try:
                target_num = float(case[k])
                break
            except Exception:
                pass
    tol = float(case.get("tolerance", case.get("rel_tol", 0.06)))
    if target_num is not None:
        cands = extract_numbers(final_text)
        if calc_val is not None:
            cands.append(calc_val)
        for v in cands:
            denom = max(abs(target_num), 1e-9)
            if abs(v - target_num) / denom <= tol or abs(v - target_num) <= 0.08:
                return True
        return False
    # Fallback keyword / expected string match
    kws = case.get("expected_keywords") or case.get("keywords") or []
    if kws:
        low = final_text.lower()
        hits = sum(1 for kw in kws if str(kw).lower() in low)
        return hits >= max(1, math.ceil(0.6 * len(kws)))
    exp_str = str(case.get("expected", case.get("answer", ""))).strip()
    if exp_str:
        exp_nums = extract_numbers(exp_str)
        if exp_nums:
            t_num = exp_nums[-1]
            cands = extract_numbers(final_text) + ([calc_val] if calc_val is not None else [])
            return any(abs(v - t_num) / max(abs(t_num), 1e-9) <= 0.06 or abs(v - t_num) <= 0.08 for v in cands)
        return exp_str.lower() in final_text.lower()
    return False

SYS_CALC = (
    "You are an offline Ethiopian Grade 12 science tutor. Use ONLY the provided textbook context. "
    "When a calculation is needed, write a single Python math expression inside <calc>...</calc> "
    "using standard operators (+, -, *, /, **) and functions (log10, sqrt, exp). "
    "Example: <calc>-log10(sqrt(1.8e-5 * 0.10))</calc>. Keep it concise."
)

proc = subprocess.Popen(
    [srv_exe, "-m", model_path, "--port", "8089", "-c", "2048", "-t", "4", "--log-disable"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)

try:
    for _ in range(60):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(0.5)

    p_srv = psutil.Process(proc.pid)
    results, lats = [], []
    passed = 0
    calc_used = 0
    calc_ok = 0
    peak_ram = 0.0

    for i, case in enumerate(in_scope, 1):
        q = case.get("question") or case.get("query") or ""
        ctx = case.get("context") or case.get("retrieved_context") or "\n".join(case.get("passages", []))
        usr_p = f"TEXTBOOK CONTEXT:\n{ctx[:1800]}\n\nQUESTION: {q}\nSolve step by step. Put the exact arithmetic expression in <calc>...</calc>."

        ans1, dt1 = ask_llm(SYS_CALC, usr_p, max_tokens=280)
        tot_dt = dt1
        calc_expr = None
        calc_val = None
        final_ans = ans1

        m = re.search(r"<calc>(.*?)</calc>", ans1, re.S)
        if m:
            calc_used += 1
            calc_expr = m.group(1).strip()
            try:
                calc_val = safe_eval_expr(calc_expr)
                calc_ok += 1
                usr_p2 = (
                    f"QUESTION: {q}\nYour expression <calc>{calc_expr}</calc> evaluated to EXACTLY {calc_val:.6g}.\n"
                    "Write the final 2-sentence answer using this exact value and proper units."
                )
                ans2, dt2 = ask_llm("You are a concise Grade 12 science tutor.", usr_p2, max_tokens=140)
                tot_dt += dt2
                final_ans = ans2
            except Exception as e:
                calc_val = None

        ok = grade_case(case, final_ans, calc_val)
        if ok:
            passed += 1
        lats.append(tot_dt)
        ram_mb = p_srv.memory_info().rss / (1024 * 1024)
        peak_ram = max(peak_ram, ram_mb)

        results.append({
            "id": case.get("id", i),
            "question": q,
            "passed": ok,
            "calc_expr": calc_expr,
            "calc_val": calc_val,
            "latency_s": round(tot_dt, 2),
            "step1_trace": ans1[:500],
            "final_answer": final_ans[:400],
        })
        print(f"[{i:02d}/{len(in_scope):02d}] pass={str(ok):5s} | dt={tot_dt:5.2f}s | calc={calc_expr} -> {calc_val}")

    summary = {
        "n_cases": len(in_scope),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, len(in_scope)), 1),
        "calc_invoked": calc_used,
        "calc_valid_eval": calc_ok,
        "median_latency_s": round(float(np.median(lats)), 2),
        "p95_latency_s": round(float(np.percentile(lats, 95)), 2),
        "llm_peak_rss_mb": round(peak_ram, 1),
        "cases": results,
    }
    with open("results/pillar3_calc_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"=== PILLAR 3 CALCULATOR-AUGMENTED QWEN2.5-1.5B ===")
    print(f"Pass Rate: {passed}/{len(in_scope)} ({summary['pass_rate_pct']}%) | Calc Used: {calc_used} (Valid: {calc_ok}) | "
          f"p50={summary['median_latency_s']}s | Peak LLM RAM={summary['llm_peak_rss_mb']} MB")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
