import subprocess
import sys
from pathlib import Path

CPP_EXAMPLES = [
    "mat_transpose_cpp.py",
    "reduce_cpp.py",
    "blur_cpp.py",
    "histogram_cpp.py",
    "gaussian_blur_cpp.py",
    "find_contours_cpp.py",
]


def main():
    root = Path(__file__).resolve().parent
    failed = []
    for name in CPP_EXAMPLES:
        script = root / name
        print("=" * 95)
        print(f"[RUN TILELANG C++ EXAMPLE] {name}")
        print("=" * 95)
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            failed.append((name, res.returncode))
    print("=" * 95)
    if failed:
        print(f"[FAILED] {failed}")
        sys.exit(1)
    print(f"[ALL {len(CPP_EXAMPLES)}/{len(CPP_EXAMPLES)} TILELANG C++ EXAMPLES PASSED]")


if __name__ == "__main__":
    main()
