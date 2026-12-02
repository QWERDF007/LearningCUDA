import subprocess
import sys
from pathlib import Path

EXAMPLES = [
    "mat_transpose_ex.py",
    "reduce_ex.py",
    "blur_ex.py",
    "histogram_ex.py",
    "gaussian_blur_ex.py",
    "find_contours_ex.py",
]


def main():
    root = Path(__file__).resolve().parent
    failed = []
    for name in EXAMPLES:
        script = root / name
        print("=" * 95)
        print(f"[RUN TILELANG PYTHON EXAMPLE] {name}")
        print("=" * 95)
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            failed.append((name, res.returncode))
    print("=" * 95)
    if failed:
        print(f"[FAILED] {failed}")
        sys.exit(1)
    print(f"[ALL {len(EXAMPLES)}/{len(EXAMPLES)} TILELANG PYTHON EXAMPLES PASSED]")


if __name__ == "__main__":
    main()
