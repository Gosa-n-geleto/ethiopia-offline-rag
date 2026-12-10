import subprocess
import sys

scripts = [
    "scripts/check_units.py",
    "scripts/clean_pdf.py",
    "scripts/split_lessons_and_exercises.py",
    "scripts/build_chunks_and_eval.py",
    "scripts/benchmark_bm25.py",
    "scripts/error_analysis.py",
    "scripts/benchmark_hybrid.py",
    "scripts/analyze_by_query_type.py",
    "scripts/benchmark_adaptive_router.py",
    "scripts/benchmark_abstention.py",
    "scripts/export_paper_artifacts.py",
]

for sc in scripts:
    print(f"\n>>> Running {sc} ...")
    res = subprocess.run([sys.executable, sc], check=True)
print("\nAll 11 pipeline and benchmark scripts completed successfully.")
