import importlib.util, json, os, re, shutil
from huggingface_hub import hf_hub_download

spec = importlib.util.find_spec("llama_cpp")
pkg_dir = os.path.dirname(spec.origin)
lib_dir = os.path.join(pkg_dir, "lib")
print("llama_cpp pkg:", pkg_dir)
if os.path.isdir(lib_dir):
    dlls = sorted(os.listdir(lib_dir))
    print("DLLs in lib:", dlls)
    avx512_tags = ("icelake", "skylakex", "sapphirerapids", "cooperlake", "cannonlake", "zen4")
    disabled_dir = os.path.join(pkg_dir, "disabled_avx512")
    moved = []
    for fn in dlls:
        if fn.lower().endswith(".dll") and any(t in fn.lower() for t in avx512_tags):
            os.makedirs(disabled_dir, exist_ok=True)
            shutil.move(os.path.join(lib_dir, fn), os.path.join(disabled_dir, fn))
            moved.append(fn)
    if moved:
        print("Moved AVX-512 DLLs:", moved)

for cmd in ["ollama", "llama-cli", "llama-server"]:
    found = shutil.which(cmd)
    if found:
        print("Found local binary:", found)

model_path = hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf", local_files_only=True)
print("Offline GGUF ready:", model_path)

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    qs = [q for q in (json.loads(line) for line in f) if not q["is_review"]]

num_pat = re.compile(r"\b(calculate|determine|what is the ph|what would be the ph|how many|mass|volume|molarity|concentration|emf|potential)\b", re.I)
quant_qs = [q for q in qs if num_pat.search(q["question"]) and re.search(r"\d", q["question"])]
print(f"\nFound {len(quant_qs)} quantitative textbook questions:")
for q in quant_qs:
    print(f"  [{q['qid']}] (Unit {q['unit']}, p.{q['exercise_pdf_page']}) {q['question']}")
