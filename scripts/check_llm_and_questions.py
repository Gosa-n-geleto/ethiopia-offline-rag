import json, os, re, time
import psutil
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

proc = psutil.Process(os.getpid())
model_path = hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf")

t0 = time.perf_counter()
llm = Llama(model_path=model_path, n_ctx=2048, n_threads=8, verbose=False)
load_s = round(time.perf_counter() - t0, 2)

t1 = time.perf_counter()
out = llm.create_chat_completion(
    messages=[{"role": "user", "content": "Calculate the pH of 0.010 M HCl. Give the final number clearly."}],
    max_tokens=96,
    temperature=0.0
)
gen_s = time.perf_counter() - t1
toks = out["usage"]["completion_tokens"]
ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

print(f"LLM Load Time: {load_s}s | Speed: {toks/gen_s:.1f} tok/s ({toks} tokens in {gen_s:.2f}s) | RAM: {ram_mb} MB")
print("Sample Output:", out["choices"][0]["message"]["content"].strip().replace("\n", " "))

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    qs = [q for q in (json.loads(line) for line in f) if not q["is_review"]]

num_pat = re.compile(r"\b(calculate|determine|what is the ph|what would be the ph|how many|mass|volume|molarity|concentration|emf|potential)\b", re.I)
quant_qs = [q for q in qs if num_pat.search(q["question"]) and re.search(r"\d", q["question"])]

print(f"\nFound {len(quant_qs)} quantitative textbook questions with numerical values:")
for q in quant_qs:
    print(f"  [{q['qid']}] (Unit {q['unit']}, p.{q['exercise_pdf_page']}) {q['question']}")
