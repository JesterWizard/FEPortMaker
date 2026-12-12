"""Run the offline FEPortMaker suites in separate interpreters on a Tk desktop."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    failed = []
    for suite in sorted((ROOT / "tests").glob("test_*.py")):
        print(f"\n{suite.name}", flush=True)
        if subprocess.run([sys.executable, "-B", str(suite)], cwd=ROOT).returncode:
            failed.append(suite.name)
    if failed:
        sys.exit("Failed suites: " + ", ".join(failed))


if __name__ == "__main__":
    main()
