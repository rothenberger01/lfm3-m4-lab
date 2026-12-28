"""Offline entry point. Recount measurements and examples without running a model."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for command in (["comparison/analyze.py"], ["benchmarks/audit.py"], ["comparison/context_check.py"],
                    ["speed/analyze.py"], ["rounding/count.py"], ["agents/verify.py"],
                    ["agents/build_replay.py", "--check"]):
        print(f"\n--- {' '.join(command)} ---", flush=True)
        subprocess.run([sys.executable, "-B", *command], cwd=ROOT, check=True)
    print("\nOffline evidence checks passed. Fresh inference and Lean are separate checks.")


if __name__ == "__main__":
    main()
