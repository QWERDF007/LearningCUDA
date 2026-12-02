import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def collect_targets(backend: str, filt: str | None) -> list[tuple[str, Path]]:
    targets: list[tuple[str, Path]] = []
    if backend in ("cuda", "all"):
        for p in sorted((ROOT / "examples" / "cuda").glob("*.py")):
            targets.append(("cuda", p))
    if backend in ("tl-py", "all"):
        for p in sorted((ROOT / "examples" / "tilelang" / "python").glob("*_ex.py")):
            targets.append(("tl-py", p))
    if backend in ("tl-cpp", "all"):
        for p in sorted((ROOT / "examples" / "tilelang" / "cpp").glob("*_cpp.py")):
            targets.append(("tl-cpp", p))
    if backend == "tl-v1":
        for p in sorted((ROOT / "src" / "tilelang" / "archive_v1").glob("*_tl.py")):
            targets.append(("tl-v1", p))

    if filt:
        key = filt.lower()
        targets = [(b, p) for (b, p) in targets if key in p.stem.lower()]
    return targets


def main():
    parser = argparse.ArgumentParser(description="LearningCUDA Unified Runner")
    parser.add_argument(
        "--backend",
        choices=["cuda", "tl-py", "tl-cpp", "tl-v1", "all"],
        default="all",
        help="Backend suite to run",
    )
    parser.add_argument("--filter", default=None, help="Substring filter on script filename")
    parser.add_argument("--dry-run", action="store_true", help="Print selected scripts without running")
    args = parser.parse_args()

    targets = collect_targets(args.backend, args.filter)
    if not targets:
        print(f"No scripts matched backend={args.backend!r}, filter={args.filter!r}")
        sys.exit(1)

    print(f"[INFO] Selected {len(targets)} scripts for backend={args.backend}")
    if args.dry_run:
        for b, p in targets:
            print(f"  [{b:6s}] {p.relative_to(ROOT)}")
        return

    failed = []
    t_start = time.perf_counter()
    for b, p in targets:
        rel = p.relative_to(ROOT)
        print("=" * 95)
        print(f"[RUN {b}] {rel}")
        print("=" * 95)
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, str(p)], cwd=str(ROOT), check=False)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            print(f"[FAIL {b}] {rel} (rc={res.returncode}, {dt:.2f}s)")
            failed.append((b, str(rel), res.returncode))
        else:
            print(f"[PASS {b}] {rel} ({dt:.2f}s)")

    total_s = time.perf_counter() - t_start
    print("=" * 95)
    if failed:
        print(f"[SUMMARY FAILED] {len(failed)}/{len(targets)} failed in {total_s:.2f}s: {failed}")
        sys.exit(1)
    print(f"[SUMMARY PASSED] All {len(targets)}/{len(targets)} scripts passed in {total_s:.2f}s!")


if __name__ == "__main__":
    main()
