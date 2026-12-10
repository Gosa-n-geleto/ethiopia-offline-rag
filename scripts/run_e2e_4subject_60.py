import ast, json, math, os, re, statistics, subprocess, time, urllib.request
from collections import Counter
import fitz
import numpy as np
import psutil

PORT = 8089
API_URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
HEALTH_URL = f"http://127.0.0.1:{PORT}/health"
CHECKPOINT_PATH = "results/e2e_4subject_60_checkpoint.jsonl"
OUT_PATH = "results/e2e_4subject_60_eval.json"

CASES = [
    {"id": "ch_01", "subject": "chemistry", "kind": "quant", "q": "Calculate the pH of a 0.010 M HCl strong acid solution.", "target": 2.0, "unit": "pH"},
    {"id": "ch_02", "subject": "chemistry", "kind": "quant", "q": "Calculate the pH of a 0.0010 M NaOH strong base solution at 25 C.", "target": 11.0, "unit": "pH"},
    {"id": "ch_03", "subject": "chemistry", "kind": "quant", "q": "Calculate the pH of a 0.10 M acetic acid (CH3COOH) solution given Ka = 1.8e-5.", "target": -math.log10(math.sqrt(1.8e-5 * 0.10)), "unit": "pH"},
    {"id": "ch_04", "subject": "chemistry", "kind": "quant", "q": "A 0.10 M weak monoprotic acid has a pH of 3.0. Calculate its percent ionization.", "target": 1.0, "unit": "%"},
    {"id": "ch_05", "subject": "chemistry", "kind": "quant", "q": "Calculate the pH of a buffer containing 0.20 M CH3COOH (Ka = 1.8e-5) and 0.40 M CH3COONa.", "target": -math.log10(1.8e-5) + math.log10(0.40 / 0.20), "unit": "pH"},
    {"id": "ch_06", "subject": "chemistry", "kind": "quant", "q": "An aqueous solution at 25 C has [H3O+] = 2.0e-4 M. Calculate its pOH.", "target": 14.0 - (-math.log10(2.0e-4)), "unit": "pOH"},
    {"id": "ch_07", "subject": "chemistry", "kind": "quant", "q": "Calculate the standard cell potential E0_cell in Volts for a galvanic cell with Zn/Zn2+ (E0 = -0.76 V) and Cu/Cu2+ (E0 = +0.34 V).", "target": 1.10, "unit": "V"},
    {"id": "ch_08", "subject": "chemistry", "kind": "quant", "q": "Calculate the standard cell potential E0_cell in Volts for a galvanic cell with Fe/Fe2+ (E0 = -0.44 V) and Ag/Ag+ (E0 = +0.80 V).", "target": 1.24, "unit": "V"},
    {"id": "ch_09", "subject": "chemistry", "kind": "quant", "q": "A steady current of 5.0 A flows through an electrolytic cell for 20 minutes. Calculate the total electric charge in Coulombs.", "target": 6000.0, "unit": "C"},
    {"id": "ch_10", "subject": "chemistry", "kind": "quant", "q": "Calculate the mass of copper (molar mass 63.5 g/mol, n = 2 electrons) deposited at the cathode by 9650 C of charge (F = 96500 C/mol).", "target": (9650.0 / 96500.0) * (63.5 / 2.0), "unit": "g"},
    {"id": "ch_11", "subject": "chemistry", "kind": "quant", "q": "Calculate the mass of silver (molar mass 108 g/mol, n = 1 electron) deposited by a 2.0 A current flowing for 965 seconds (F = 96500 C/mol).", "target": (2.0 * 965.0 / 96500.0) * 108.0, "unit": "g"},
    {"id": "ch_12", "subject": "chemistry", "kind": "quant", "q": "What volume in mL of 0.20 M NaOH is required to completely neutralize 25.0 mL of 0.40 M HCl?", "target": 50.0, "unit": "mL"},
    {"id": "ch_13", "subject": "chemistry", "kind": "concept", "q": "According to the Bronsted-Lowry theory of acids and bases, what term describes a substance that donates a proton (H+)?", "keywords": ["acid"]},
    {"id": "ch_14", "subject": "chemistry", "kind": "concept", "q": "What industrial process synthesizes ammonia (NH3) from nitrogen and hydrogen gases using an iron catalyst?", "keywords": ["haber"]},
    {"id": "ch_15", "subject": "chemistry", "kind": "concept", "q": "What is the name of the alkene monomer polymerized to produce polyethylene (polyethene)?", "keywords": ["ethene", "ethylene"]},
    {"id": "ph_01", "subject": "physics", "kind": "quant", "q": "A ball is launched horizontally from a 45 m high cliff with speed 20 m/s (take g = 10 m/s^2). Calculate the horizontal range in meters.", "target": 60.0, "unit": "m"},
    {"id": "ph_02", "subject": "physics", "kind": "quant", "q": "A projectile is fired at 40 m/s at 30 degrees above the horizontal (g = 10 m/s^2). Calculate its maximum height in meters.", "target": 20.0, "unit": "m"},
    {"id": "ph_03", "subject": "physics", "kind": "quant", "q": "A 2.0 kg stone moves in a horizontal circle of radius 4.0 m at a constant speed of 6.0 m/s. Calculate the centripetal force in Newtons.", "target": 18.0, "unit": "N"},
    {"id": "ph_04", "subject": "physics", "kind": "quant", "q": "A force of 25 N is applied perpendicularly at the end of a 0.40 m wrench. Calculate the torque in N*m.", "target": 10.0, "unit": "N*m"},
    {"id": "ph_05", "subject": "physics", "kind": "quant", "q": "A flywheel with moment of inertia 4.0 kg*m^2 rotates at an angular speed of 5.0 rad/s. Calculate its rotational kinetic energy in Joules.", "target": 50.0, "unit": "J"},
    {"id": "ph_06", "subject": "physics", "kind": "quant", "q": "Calculate the gauge pressure in Pascals at a depth of 12 m below freshwater (density = 1000 kg/m^3, g = 9.8 m/s^2).", "target": 117600.0, "unit": "Pa"},
    {"id": "ph_07", "subject": "physics", "kind": "quant", "q": "A hydraulic lift has piston areas 0.02 m^2 and 0.50 m^2. Calculate the input force in Newtons on the small piston needed to lift a 10000 N car.", "target": 400.0, "unit": "N"},
    {"id": "ph_08", "subject": "physics", "kind": "quant", "q": "A metal block of volume 0.005 m^3 is fully submerged in water (density = 1000 kg/m^3, g = 9.8 m/s^2). Calculate the buoyant force in Newtons.", "target": 49.0, "unit": "N"},
    {"id": "ph_09", "subject": "physics", "kind": "quant", "q": "Water flows through a pipe of area 0.04 m^2 at 2.5 m/s into a narrower section of area 0.01 m^2. Calculate the speed in the narrower section in m/s.", "target": 10.0, "unit": "m/s"},
    {"id": "ph_10", "subject": "physics", "kind": "quant", "q": "Water (density = 1000 kg/m^3) flows horizontally in a pipe where speed rises from 2.0 m/s to 6.0 m/s. If pressure in the wider section is 50000 Pa, find the pressure in the narrower section in Pascals.", "target": 34000.0, "unit": "Pa"},
    {"id": "ph_11", "subject": "physics", "kind": "quant", "q": "A charge of 2.0e-6 C moves at 5.0e4 m/s perpendicular to a 0.40 T magnetic field. Calculate the magnetic force in Newtons.", "target": 0.04, "unit": "N"},
    {"id": "ph_12", "subject": "physics", "kind": "quant", "q": "A straight wire of length 0.80 m carries 5.0 A perpendicular to a 0.25 T magnetic field. Calculate the magnetic force on the wire in Newtons.", "target": 1.0, "unit": "N"},
    {"id": "ph_13", "subject": "physics", "kind": "quant", "q": "A coil of 200 turns experiences a magnetic flux change of 0.015 Wb in 0.05 s. Calculate the magnitude of the induced emf in Volts.", "target": 60.0, "unit": "V"},
    {"id": "ph_14", "subject": "physics", "kind": "quant", "q": "An ideal step-down transformer has 1200 primary turns and 300 secondary turns. If the primary voltage is 240 V, calculate the secondary voltage in Volts.", "target": 60.0, "unit": "V"},
    {"id": "ph_15", "subject": "physics", "kind": "quant", "q": "In a common-emitter BJT amplifier, base current is 0.05 mA and current gain beta is 120. Calculate the collector current in mA.", "target": 6.0, "unit": "mA"},
    {"id": "ma_01", "subject": "mathematics", "kind": "quant", "q": "Find the 20th term of the arithmetic sequence with first term 7 and common difference 4.", "target": 83.0, "unit": ""},
    {"id": "ma_02", "subject": "mathematics", "kind": "quant", "q": "Calculate the sum of the first 15 terms of the arithmetic series 3 + 7 + 11 + ...", "target": 465.0, "unit": ""},
    {"id": "ma_03", "subject": "mathematics", "kind": "quant", "q": "Find the sum of the infinite geometric series 12 + 4 + 4/3 + ...", "target": 18.0, "unit": ""},
    {"id": "ma_04", "subject": "mathematics", "kind": "quant", "q": "Find the 6th term of the geometric sequence with first term 3 and common ratio 2.", "target": 96.0, "unit": ""},
    {"id": "ma_05", "subject": "mathematics", "kind": "quant", "q": "For f(x) = 3x^3 - 4x^2 + 5x - 2, calculate the derivative f'(2).", "target": 25.0, "unit": ""},
    {"id": "ma_06", "subject": "mathematics", "kind": "quant", "q": "Find the minimum value of the quadratic function f(x) = x^2 - 8x + 21.", "target": 5.0, "unit": ""},
    {"id": "ma_07", "subject": "mathematics", "kind": "quant", "q": "Evaluate the definite integral of (3x^2 + 2x) dx from x = 1 to x = 4.", "target": 78.0, "unit": ""},
    {"id": "ma_08", "subject": "mathematics", "kind": "quant", "q": "Calculate the area bounded by y = 6x^2, the x-axis, and the lines x = 0 and x = 3.", "target": 54.0, "unit": ""},
    {"id": "ma_09", "subject": "mathematics", "kind": "quant", "q": "Calculate the population variance of the data set {4, 8, 6, 10, 12}.", "target": 8.0, "unit": ""},
    {"id": "ma_10", "subject": "mathematics", "kind": "quant", "q": "A dataset has mean 50 and standard deviation 10. Calculate its coefficient of variation in percent.", "target": 20.0, "unit": "%"},
    {"id": "ma_11", "subject": "mathematics", "kind": "quant", "q": "Maximize Z = 5x + 3y subject to x >= 0, y >= 0, x + y <= 10, and x <= 6. What is the maximum value of Z?", "target": 42.0, "unit": ""},
    {"id": "ma_12", "subject": "mathematics", "kind": "quant", "q": "Minimize C = 4x + 7y subject to x >= 0, y >= 0, x + y >= 8, and y >= 2. What is the minimum value of C?", "target": 38.0, "unit": ""},
    {"id": "ma_13", "subject": "mathematics", "kind": "quant", "q": "An investment of 10000 ETB earns 8% annual interest compounded annually for 3 years. Calculate the final amount in ETB.", "target": 10000.0 * (1.08 ** 3), "unit": "ETB"},
    {"id": "ma_14", "subject": "mathematics", "kind": "quant", "q": "A machine costs 50000 ETB and has a salvage value of 5000 ETB after 5 years. Calculate the annual straight-line depreciation in ETB.", "target": 9000.0, "unit": "ETB"},
    {"id": "ma_15", "subject": "mathematics", "kind": "quant", "q": "An item with marked price 1200 ETB is sold at a 15% discount. Calculate the selling price in ETB.", "target": 1020.0, "unit": "ETB"},
    {"id": "bi_01", "subject": "biology", "kind": "quant", "q": "In a population in Hardy-Weinberg equilibrium, the recessive allele frequency q is 0.30. Calculate the percentage of heterozygous carriers (2pq).", "target": 42.0, "unit": "%"},
    {"id": "bi_02", "subject": "biology", "kind": "quant", "q": "In a population of 1000 individuals in Hardy-Weinberg equilibrium, 160 display the recessive phenotype (q^2). Calculate the dominant allele frequency p.", "target": 0.60, "unit": ""},
    {"id": "bi_03", "subject": "biology", "kind": "quant", "q": "Anaerobic glycolysis yields 2 net ATP per glucose molecule. How many net ATP molecules are produced from 5 glucose molecules?", "target": 10.0, "unit": "ATP"},
    {"id": "bi_04", "subject": "biology", "kind": "quant", "q": "A bacterial cell divides by binary fission every 20 minutes. Starting from 1 bacterium, how many bacteria exist after 120 minutes?", "target": 64.0, "unit": "cells"},
    {"id": "bi_05", "subject": "biology", "kind": "quant", "q": "A double-stranded DNA molecule contains 22% guanine (G) bases. According to Chargaff's rule, what percentage of the bases are adenine (A)?", "target": 28.0, "unit": "%"},
    {"id": "bi_06", "subject": "biology", "kind": "quant", "q": "Producers capture 20000 kJ of energy. Assuming 10% energy transfer per trophic level, how many kJ reach the secondary consumers (third trophic level)?", "target": 200.0, "unit": "kJ"},
    {"id": "bi_07", "subject": "biology", "kind": "quant", "q": "Synthesizing one glucose molecule in the Calvin cycle requires 18 ATP. How many ATP molecules are required to synthesize 4 glucose molecules?", "target": 72.0, "unit": "ATP"},
    {"id": "bi_08", "subject": "biology", "kind": "quant", "q": "A student views a bacterium using a 10x eyepiece and 40x objective lens. If the image measures 2000 micrometers, calculate the actual cell size in micrometers.", "target": 5.0, "unit": "um"},
    {"id": "bi_09", "subject": "biology", "kind": "concept", "q": "Which group of bacteria retains the crystal violet dye and appears purple after Gram staining?", "keywords": ["gram-positive", "gram positive"]},
    {"id": "bi_10", "subject": "biology", "kind": "concept", "q": "In which specific fluid-filled region of the chloroplast do the light-independent reactions (Calvin cycle) occur?", "keywords": ["stroma"]},
    {"id": "bi_11", "subject": "biology", "kind": "concept", "q": "In which compartment of a eukaryotic cell does glycolysis take place?", "keywords": ["cytoplasm", "cytosol"]},
    {"id": "bi_12", "subject": "biology", "kind": "concept", "q": "What is the insulating lipid-rich layer formed by Schwann cells around a peripheral neuron axon to speed up nerve impulse conduction?", "keywords": ["myelin"]},
    {"id": "bi_13", "subject": "biology", "kind": "concept", "q": "Which hormone secreted by beta cells of the pancreas lowers blood glucose concentration?", "keywords": ["insulin"]},
    {"id": "bi_14", "subject": "biology", "kind": "concept", "q": "What is the structural and functional filtration unit of the human kidney?", "keywords": ["nephron"]},
    {"id": "bi_15", "subject": "biology", "kind": "concept", "q": "Name the primary greenhouse gas emitted by burning fossil fuels that is the largest anthropogenic driver of global warming.", "keywords": ["carbon dioxide", "co2"]},
]

def find_file(pred):
    hits = []
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "__pycache__", "paper", "paper_final")]
        for fn in files:
            p = os.path.join(root, fn)
            if pred(p, fn.lower()): hits.append(p)
    return sorted(hits)

def find_g12_books():
    pdfs = find_file(lambda p, f: f.endswith(".pdf") and "12" in p.lower() and "paper" not in p.lower())
    books = {}
    for subj, keys in [("chemistry", ["chem"]), ("physics", ["phys"]), ("biology", ["bio"]), ("mathematics", ["math"])]:
        for p in pdfs:
            pl = os.path.basename(p).lower()
            if any(k in pl for k in keys) and "english" not in pl and "ict" not in pl:
                books[subj] = p; break
    return books

STOPWORDS = {"the","a","an","and","or","of","to","in","is","are","was","were","be","by","for","on","at","from","with","that","this","as","it","its","into","which","what","how","calculate","find","determine","given","using","if","when","where","during","about"}

def eq_tokenize(text):
    text = re.sub(r"([A-Za-z0-9]+)\s*([+-])(?=\s|$|[.,;)])", r"\1\2", text)
    out = []
    for t in re.findall(r"[A-Za-z0-9_]+[+-]?|[0-9]+\.[0-9]+", text.lower()):
        if t in STOPWORDS or len(t) <= 1: continue
        out.append(t)
        if t.endswith(("+", "-")): out.append(t[:-1])
    return out

def build_4book_index(books):
    chunks = []
    for subj, path in books.items():
        doc = fitz.open(path); cur_unit = 1
        for pno, page in enumerate(doc, 1):
            txt = page.get_text("text")
            m = re.search(r"\bUNIT\s+([1-6])\b", txt[:350], flags=re.I)
            if m: cur_unit = int(m.group(1))
            clean = re.sub(r"\s+", " ", txt).strip()
            if len(clean) < 100: continue
            for i in range(0, len(clean), 750):
                piece = clean[i:i+850]
                if len(piece) >= 140:
                    chunks.append({"subject": subj, "unit": cur_unit, "page": pno, "group": f"{subj}_u{cur_unit}", "text": piece, "tokens": eq_tokenize(piece)})
        doc.close()
    N = len(chunks); df = Counter()
    for ch in chunks:
        for t in set(ch["tokens"]): df[t] += 1
    avgdl = sum(len(c["tokens"]) for c in chunks) / max(1, N)
    idf = {t: math.log(1.0 + (N - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    vocab = sorted([t for t, c in df.items() if c >= 2], key=lambda t: -df[t])[:6000]
    v2i = {t: i for i, t in enumerate(vocab)}; V = len(vocab)
    X = np.zeros((N, V), dtype=np.float32)
    for idx, ch in enumerate(chunks):
        for t, f in Counter(ch["tokens"]).items():
            j = v2i.get(t)
            if j is not None: X[idx, j] = (1.0 + math.log(f)) * idf[t]
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    groups = sorted(set(c["group"] for c in chunks)); g2i = {g: i for i, g in enumerate(groups)}
    C = np.zeros((len(groups), V), dtype=np.float32)
    for idx, ch in enumerate(chunks): C[g2i[ch["group"]]] += X[idx]
    C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
    postings = {}
    for idx, ch in enumerate(chunks):
        for t, f in Counter(ch["tokens"]).items(): postings.setdefault(t, []).append((idx, f))
    return {"chunks": chunks, "N": N, "avgdl": avgdl, "idf": idf, "v2i": v2i, "X": X, "C": C, "groups": groups, "chunk_g": np.array([g2i[c["group"]] for c in chunks], dtype=np.int32), "postings": postings, "doc_lens": np.array([len(c["tokens"]) for c in chunks], dtype=np.float32)}

def retrieve_top_k(index, query, k=3):
    qtoks = eq_tokenize(query); N = index["N"]; bm = np.zeros(N, dtype=np.float32); dl = index["doc_lens"]; avgdl = index["avgdl"]
    for t in qtoks:
        if t in index["postings"]:
            w = index["idf"][t]
            for idx, f in index["postings"][t]: bm[idx] += w * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl[idx] / avgdl))
    qv = np.zeros(len(index["v2i"]), dtype=np.float32)
    for t, f in Counter(qtoks).items():
        j = index["v2i"].get(t)
        if j is not None: qv[j] = (1.0 + math.log(f)) * index["idf"].get(t, 1.0)
    qv /= (np.linalg.norm(qv) + 1e-12); tf = index["X"] @ qv
    sig = index["C"] @ qv; s0 = sig - np.max(sig); p0 = np.exp(s0 / 0.08); p0 /= (np.sum(p0) + 1e-12)
    H = float(-np.sum(p0 * np.log(p0 + 1e-12)) / math.log(max(2, len(index["groups"]))))
    pg = np.exp(s0 / (0.08 + 0.42 * H)); pg /= (np.sum(pg) + 1e-12)
    rbm = np.empty(N, dtype=np.int32); rbm[np.argsort(-bm)] = np.arange(1, N + 1)
    rtf = np.empty(N, dtype=np.int32); rtf[np.argsort(-tf)] = np.arange(1, N + 1)
    scores = (1.0 + 1.5 * ((1.0 - H) ** 2) * pg[index["chunk_g"]]) * (1.5 / (20.0 + rbm) + 1.2 / (20.0 + rtf))
    return [index["chunks"][i] for i in np.argsort(-scores)[:k]]

SAFE_FUNCS = {"sqrt": math.sqrt, "log10": math.log10, "log": math.log, "ln": math.log, "exp": math.exp, "abs": abs, "pow": pow, "round": round, "sin": math.sin, "cos": math.cos, "tan": math.tan, "radians": math.radians}
SAFE_CONSTS = {"pi": math.pi, "e": math.e}

def _eval_node(node):
    if isinstance(node, ast.Expression): return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return float(node.value)
    if isinstance(node, ast.Name) and node.id in SAFE_CONSTS: return float(SAFE_CONSTS[node.id])
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd): return +v
        if isinstance(node.op, ast.USub): return -v
    if isinstance(node, ast.BinOp):
        a, b = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Add): return a + b
        if isinstance(node.op, ast.Sub): return a - b
        if isinstance(node.op, ast.Mult): return a * b
        if isinstance(node.op, ast.Div): return a / b
        if isinstance(node.op, ast.Pow):
            if abs(b) > 100: raise ValueError("Exp too large")
            return a ** b
        if isinstance(node.op, ast.Mod): return a % b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS:
        return float(SAFE_FUNCS[node.func.id](*[_eval_node(a) for a in node.args]))
    raise ValueError(f"Unsupported: {type(node).__name__}")

def safe_ast_calc(expr):
    val = _eval_node(ast.parse(expr.strip().replace("^", "**"), mode="eval"))
    if not math.isfinite(val): raise ValueError("Non-finite")
    return val

def call_llm(sys_p, usr_p, max_tokens=200):
    payload = json.dumps({"messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], "temperature": 0.0, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(API_URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); raw = urllib.request.urlopen(req, timeout=180).read().decode("utf-8"); dt = time.perf_counter() - t0
    return json.loads(raw)["choices"][0]["message"]["content"].strip(), dt

def extract_numbers(text):
    t = text.replace(",", ""); nums = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(?:[xX*×]\s*10\^?\(?(-?\d+)\)?)", t):
        try: nums.append(float(m.group(1)) * (10.0 ** int(m.group(2))))
        except Exception: pass
    for m in re.finditer(r"(?<![A-Za-z_])(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", t):
        try: nums.append(float(m.group(1)))
        except Exception: pass
    return nums

def grade_answer(case, text):
    if case["kind"] == "concept": return any(kw in text.lower() for kw in case["keywords"])
    target = float(case["target"]); tol = max(0.025 * abs(target), 0.02 if abs(target) >= 0.5 else 0.002)
    m = re.search(r"final\s*answer\s*[:=]\s*(.*)", text, flags=re.I)
    zone = m.group(1) if m else "\n".join(text.strip().splitlines()[-2:])
    for v in extract_numbers(zone):
        if abs(v - target) <= tol: return True
    all_nums = extract_numbers(text)
    return bool(all_nums and abs(all_nums[-1] - target) <= tol)

def ensure_server():
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=2) as r:
            if r.status == 200: return None
    except Exception: pass
    exes = find_file(lambda p, f: f == "llama-server.exe"); ggufs = ['C:\\Users\\ENVY\\.cache\\huggingface\\hub\\models--Qwen--Qwen2.5-1.5B-Instruct-GGUF\\snapshots\\91cad51170dc346986eccefdc2dd33a9da36ead9\\qwen2.5-1.5b-instruct-q4_k_m.gguf']
    if not exes or not ggufs: raise RuntimeError(f"Missing llama-server.exe ({exes}) or .gguf ({ggufs})")
    proc = subprocess.Popen([exes[0], "-m", ggufs[0], "-c", "2048", "-t", "8", "--host", "127.0.0.1", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(90):
        time.sleep(1.0)
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=2) as r:
                if r.status == 200: print("llama-server ready on port 8089."); return proc
        except Exception: pass
    proc.terminate(); raise RuntimeError("llama-server timeout")

def main():
    os.makedirs("results", exist_ok=True); books = find_g12_books()
    print("Found Grade 12 PDFs:", {k: os.path.basename(v) for k, v in books.items()})
    assert len(books) == 4, f"Expected 4 Grade 12 PDFs, found: {books}"
    index = build_4book_index(books); print(f"Built unified 4-book index: {index['N']} chunks.")
    done = {}
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip(): rec = json.loads(line); done[rec["id"]] = rec
        print(f"Resuming: {len(done)}/{len(CASES)} already completed.")
    srv_proc = ensure_server(); peak_rss = 0.0
    def sample_rss():
        nonlocal peak_rss
        for p in psutil.process_iter(["name", "memory_info"]):
            if p.info["name"] and "llama-server" in p.info["name"].lower():
                peak_rss = max(peak_rss, p.info["memory_info"].rss / (1024 * 1024))
    SYS_CB = "You are an Ethiopian Grade 12 science tutor. Solve concisely and end with 'Final Answer: <answer>'."
    SYS_RAG = "You are an Ethiopian Grade 12 science tutor. Use the textbook excerpts below to solve accurately and concisely. End with 'Final Answer: <answer>'."
    SYS_CALC = "You are an Ethiopian Grade 12 science tutor with a Python calculator. Use the textbook excerpts below. If numerical calculation is needed, output ONLY one pure Python math expression inside <calc>...</calc> using ONLY numbers and operators (+,-,*,/,**,sqrt,log10,log,sin,cos,radians,pi). NEVER put units or words inside <calc>. Example: <calc>-log10(sqrt(1.8e-5 * 0.10))</calc>. For conceptual questions needing no arithmetic, skip <calc> and end with 'Final Answer: <answer>'."
    try:
        for i, case in enumerate(CASES, 1):
            if case["id"] in done: continue
            top = retrieve_top_k(index, case["q"], k=3)
            ctx = "\n\n".join(f"[{c['subject'].title()} Unit {c['unit']}, p.{c['page']}]: {c['text'][:450]}" for c in top)
            rag_p = f"Textbook Context:\n{ctx}\n\nQuestion: {case['q']}"
            cb_out, cb_t = call_llm(SYS_CB, case["q"], 200); cb_ok = grade_answer(case, cb_out); sample_rss()
            rag_out, rag_t = call_llm(SYS_RAG, rag_p, 200); rag_ok = grade_answer(case, rag_out); sample_rss()
            c1_out, c1_t = call_llm(SYS_CALC, rag_p, 160)
            m = re.search(r"<calc>(.*?)</calc>", c1_out, flags=re.S | re.I)
            inv, expr, val, err, c2_t, f_out = m is not None, (m.group(1).strip() if m else None), None, None, 0.0, c1_out
            if inv:
                try:
                    val = safe_ast_calc(expr)
                    f_out, c2_t = call_llm(SYS_CB, f"Question: {case['q']}\nExpression <calc>{expr}</calc> = {val:.6g}.\nState the final answer in one short line ending with 'Final Answer: <value>'.", 80)
                except Exception as e: err = str(e)
            calc_ok = grade_answer(case, f_out); sample_rss()
            rec = {"id": case["id"], "subject": case["subject"], "kind": case["kind"], "question": case["q"], "target": case.get("target"), "keywords": case.get("keywords"), "retrieved_subjects": [c["subject"] for c in top], "cb_ok": cb_ok, "cb_lat_s": round(cb_t, 2), "cb_out": cb_out[:300], "rag_ok": rag_ok, "rag_lat_s": round(rag_t, 2), "rag_out": rag_out[:300], "calc_ok": calc_ok, "calc_lat_s": round(c1_t + c2_t, 2), "calc_invoked": inv, "calc_expr": expr, "calc_val": val, "calc_err": err, "calc_out": f_out[:300]}
            done[case["id"]] = rec
            with open(CHECKPOINT_PATH, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
            print(f"[{i:02d}/60] {case['id']} | CB={int(cb_ok)} RAG={int(rag_ok)} CALC={int(calc_ok)} | inv={int(inv)} val={val if val is not None else '-'} | {cb_t+rag_t+c1_t+c2_t:.1f}s")
    finally:
        if srv_proc is not None: srv_proc.terminate()
    records = [done[c["id"]] for c in CASES]
    def summ(sub):
        n = len(sub); inv = sum(1 for r in sub if r["calc_invoked"]); val = sum(1 for r in sub if r["calc_val"] is not None)
        return {"n": n, "cb_correct": sum(r["cb_ok"] for r in sub), "cb_pct": round(100*sum(r["cb_ok"] for r in sub)/max(1,n),1), "rag_correct": sum(r["rag_ok"] for r in sub), "rag_pct": round(100*sum(r["rag_ok"] for r in sub)/max(1,n),1), "calc_correct": sum(r["calc_ok"] for r in sub), "calc_pct": round(100*sum(r["calc_ok"] for r in sub)/max(1,n),1), "calc_invoked": inv, "calc_valid": val, "cb_p50_s": round(statistics.median([r["cb_lat_s"] for r in sub]),2), "rag_p50_s": round(statistics.median([r["rag_lat_s"] for r in sub]),2), "calc_p50_s": round(statistics.median([r["calc_lat_s"] for r in sub]),2)}
    summary = {"n_total": len(records), "llm_peak_rss_mb": round(peak_rss, 1), "overall": summ(records), "quantitative_only": summ([r for r in records if r["kind"]=="quant"]), "conceptual_only": summ([r for r in records if r["kind"]=="concept"]), "per_subject": {s: summ([r for r in records if r["subject"]==s]) for s in ("chemistry","physics","biology","mathematics")}, "records": records}
    with open(OUT_PATH, "w", encoding="utf-8") as f: json.dump(summary, f, indent=2)
    print("\n=== 4-SUBJECT END-TO-END SUMMARY (n=60) ===")
    for k, v in [("OVERALL (n=60)", summary["overall"]), ("QUANT (n=50)", summary["quantitative_only"]), ("CONCEPT (n=10)", summary["conceptual_only"])]:
        print(f"{k:16s} | CB={v['cb_correct']}/{v['n']} ({v['cb_pct']}%) | RAG={v['rag_correct']}/{v['n']} ({v['rag_pct']}%) | CALC={v['calc_correct']}/{v['n']} ({v['calc_pct']}%) | AST={v['calc_valid']}/{v['calc_invoked']}")
    for s, v in summary["per_subject"].items():
        print(f"{s.title():16s} | CB={v['cb_correct']}/{v['n']} ({v['cb_pct']}%) | RAG={v['rag_correct']}/{v['n']} ({v['rag_pct']}%) | CALC={v['calc_correct']}/{v['n']} ({v['calc_pct']}%) | AST={v['calc_valid']}/{v['calc_invoked']} | p50={v['calc_p50_s']}s")
    print(f"Peak LLM RSS: {summary['llm_peak_rss_mb']} MB -> Saved {OUT_PATH}")

if __name__ == "__main__":
    main()
