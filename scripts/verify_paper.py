import os, re, shutil, subprocess, zipfile

with open("paper/main.tex", encoding="utf-8") as f:
    tex = f.read()

stack = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
    kind, env = m.group(1), m.group(2)
    if kind == "begin":
        stack.append(env)
    else:
        assert stack and stack[-1] == env, f"Mismatched end{{{env}}} with stack {stack}"
        stack.pop()
assert not stack, f"Unclosed environments: {stack}"
assert tex.count("{") == tex.count("}"), "Unbalanced braces"

figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
for fg in figs:
    assert os.path.exists(os.path.join("paper", fg)), f"Missing figure: {fg}"

print(f"LaTeX check PASSED: all nested environments balanced, {len(figs)} figures verified.")

with zipfile.ZipFile("paper_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk("paper"):
        for fn in files:
            full = os.path.join(root, fn)
            zf.write(full, os.path.relpath(full, "paper"))
print("Created Overleaf-ready bundle: paper_overleaf.zip")

if shutil.which("pdflatex"):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd="paper", stdout=subprocess.DEVNULL)
    if shutil.which("bibtex"):
        subprocess.run(["bibtex", "main"], cwd="paper", stdout=subprocess.DEVNULL)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd="paper", stdout=subprocess.DEVNULL)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd="paper", stdout=subprocess.DEVNULL)
    print("Compiled PDF:", os.path.exists("paper/main.pdf"))
else:
    print("pdflatex not installed locally; upload paper_overleaf.zip directly to Overleaf to compile.")
