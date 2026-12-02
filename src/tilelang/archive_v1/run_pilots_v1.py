import subprocess
import sys
from pathlib import Path

PILOTS_V1 = [
    "transpose_tl.py",
    "reduce_tl.py",
    "blur_tl.py",
    "histogram_tl.py",
    "gaussian_blur_tl.py",
    "classify_boundary_tl.py",
]


def main():
    root = Path(__file__).resolve().parent
    failed = []
    for name in PILOTS_V1:
        script = root / name
        print("=" * 95)
        print(f"[RUN ARCHIVED V1 PILOT] {name}")
        print("=" * 95)
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            failed.append((name, res.returncode))
    print("=" * 95)
    if failed:
        print(f"[FAILED] {failed}")
        sys.exit(1)
    print(f"[ALL {len(PILOTS_V1)}/{len(PILOTS_V1)} ARCHIVED V1 TILELANG PILOTS PASSED]")


if __name__ == "__main__":
    main()
