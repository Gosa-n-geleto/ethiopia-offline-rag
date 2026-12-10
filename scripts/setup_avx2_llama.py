import json, os, subprocess, time, urllib.request, zipfile
from huggingface_hub import hf_hub_download

os.makedirs("tools/llama_cpp", exist_ok=True)
rel_json = "tools/releases.json"
subprocess.run(["curl.exe", "-fsSL", "--retry", "15", "--retry-delay", "2", "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8", "-o", rel_json], check=True)

with open(rel_json, encoding="utf-8") as f:
    releases = json.load(f)

gpu_tags = ("cuda", "cudart", "vulkan", "hip", "sycl", "opencl", "kompute", "arm64", "noavx")
zip_asset = None
for rel in releases:
    cands = [
        a for a in rel.get("assets", [])
        if a["name"].lower().endswith(".zip") and "win" in a["name"].lower()
        and ("x64" in a["name"].lower() or "win64" in a["name"].lower())
        and not any(g in a["name"].lower() for g in gpu_tags)
    ]
    if cands:
        zip_asset = next((a for a in cands if "cpu" in a["name"].lower()), cands[0])
        break

zip_path = os.path.join("tools", zip_asset["name"])
print("Downloading:", zip_asset["name"])
subprocess.run(["curl.exe", "-fL", "--retry", "15", "--retry-delay", "2", "-C", "-", zip_asset["browser_download_url"], "-o", zip_path], check=True)

with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall("tools/llama_cpp")

srv_exe = next(os.path.join(r, f) for r, _, fs in os.walk("tools/llama_cpp") for f in fs if f.lower() == "llama-server.exe")
print("Server ready:", srv_exe)

model_path = hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf", local_files_only=True)
proc = subprocess.Popen([srv_exe, "-m", model_path, "--host", "127.0.0.1", "--port", "8089", "-c", "2048", "-t", "8"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.5)
    payload = json.dumps({"messages": [{"role": "user", "content": "Calculate the pH of 0.010 M HCl. State the final number clearly."}], "temperature": 0.0, "max_tokens": 96}).encode()
    t0 = time.perf_counter()
    resp = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8089/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}), timeout=60).read().decode())
    dt = round(time.perf_counter() - t0, 2)
    print(f"Warmup ({dt}s):", resp["choices"][0]["message"]["content"].strip().replace("\n", " "))
finally:
    proc.terminate()
    proc.wait(timeout=5)
