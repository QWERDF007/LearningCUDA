import importlib.util
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

# 1. Import torch & cpp_extension while system CUDA 11.8 + g++ are active for untouched baseline CUDA extensions
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "Ampere")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_tl")

import torch
from torch.utils.cpp_extension import include_paths as torch_include_paths
from torch.utils.cpp_extension import library_paths as torch_library_paths
from torch.utils.cpp_extension import load

# 2. Switch CUDA_HOME & CXX to CUDA 12.0 + Conda GCC 11.2 BEFORE importing tilelang (-std=c++20)
os.environ["TILELANG_CACHE_DIR"] = "/tmp/tilelang_cache"
os.environ["CUDA_HOME"] = "/usr/local/cuda-12.0"
os.environ["CXX"] = "/data4/anaconda/envs/dhe/bin/x86_64-conda-linux-gnu-g++"
os.environ["CC"] = "/data4/anaconda/envs/dhe/bin/x86_64-conda-linux-gnu-gcc"
os.environ["PATH"] = "/usr/local/cuda-12.0/bin:/data4/anaconda/envs/dhe/bin:" + os.environ.get("PATH", "")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "common"))
from helper import compute_accuracy_info  # noqa: E402


def bench_op(fn, *args, warmup: int = 20, iters: int = 200):
    """Benchmark GPU op using synchronized wall-clock average (matches repo convention)."""
    for _ in range(warmup):
        out = fn(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return out, (t1 - t0) * 1000.0 / iters


def load_cuda_baseline(kernel_dir: str, cu_name: str, ext_name: str):
    """Compile and load an untouched CUDA baseline kernel from src/cuda/ (CUDA 11.8 + PyTorch C++17)."""
    cu_path = REPO_ROOT / "src" / "cuda" / kernel_dir / cu_name
    return load(
        name=ext_name,
        sources=[str(cu_path)],
        extra_include_paths=[str(REPO_ROOT / "src" / "common")],
        extra_cuda_cflags=[
            "-O3",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
        ],
        extra_cflags=["-std=c++17"],
    )


def compile_cubin_from_tl_source(name: str, cu_path: Path, extra_includes: list[str]) -> Path:
    """Compile TileLang exported CUDA kernel source to cubin via nvcc 12.0 --cubin (avoids host GCC11 static_assert bug)."""
    out_cubin = Path("/tmp/tilelang_cache") / f"{name}.cubin"
    out_cubin.parent.mkdir(parents=True, exist_ok=True)
    incs = [f"-I{p}" for p in extra_includes]
    cmd = [
        "/usr/local/cuda-12.0/bin/nvcc",
        "-ccbin=/data4/anaconda/envs/dhe/bin/x86_64-conda-linux-gnu-g++",
        "--cubin",
        "-O3",
        "-std=c++20",
        "--use_fast_math",
        "-arch=sm_86",
        *incs,
        "-I/usr/local/cuda-12.0/include",
        str(cu_path),
        "-o",
        str(out_cubin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc --cubin failed:\n{res.stdout}\n{res.stderr}")
    return out_cubin


def compile_cpp_torch_ext(name: str, cpp_path: Path, extra_includes: list[str] = (), extra_ldflags: list[str] = ()):
    """Compile a pure C++ PyTorch extension using GCC 11 (-std=c++17)."""
    out_so = Path("/tmp/tilelang_cache") / f"{name}.so"
    out_so.parent.mkdir(parents=True, exist_ok=True)
    py_inc = sysconfig.get_path("include")
    incs = [f"-I{p}" for p in (list(extra_includes) + torch_include_paths(cuda=True) + [py_inc])]
    libs = [f"-L{p}" for p in torch_library_paths(cuda=True)]
    cmd = [
        "/data4/anaconda/envs/dhe/bin/x86_64-conda-linux-gnu-g++",
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        f"-DTORCH_EXTENSION_NAME={name}",
        "-D_GLIBCXX_USE_CXX11_ABI=0",
        *incs,
        str(cpp_path),
        *libs,
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-ltorch_python",
        "-lc10",
        "-lc10_cuda",
        *list(extra_ldflags),
        "-o",
        str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"g++ C++ ext build failed:\n{res.stdout}\n{res.stderr}")
    spec = importlib.util.spec_from_file_location(name, str(out_so))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def count_code_lines(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith(("//", "#")))


def inspect_codegen(kernel, label: str = "kernel"):
    """Print key instruction indicators from TileLang generated CUDA C++ source."""
    src = kernel.get_kernel_source()
    tokens = {
        "float4": src.count("float4"),
        "uint4": src.count("uint4"),
        "uint2": src.count("uint2"),
        "ldg": src.count("ldg"),
        "stg": src.count("stg"),
        "shared": src.count("__shared__"),
        "syncthreads": src.count("__syncthreads"),
        "ballot": src.count("ballot"),
        "shfl": src.count("shfl"),
        "AtomicAdd": src.count("AtomicAdd") + src.count("atomicAdd"),
        "swizzle": src.count("rasterization"),
    }
    present = ", ".join(f"{k}={v}" for k, v in tokens.items() if v > 0)
    print(f"  [Codegen {label}] lines={len(src.splitlines())} | {present or 'scalar-only'}")
    return src


def export_tl_so(kernel, name: str) -> str:
    """Export compiled TileLang kernel to TVM-FFI shared library under /tmp/tilelang_cache."""
    out_so = Path("/tmp/tilelang_cache") / f"{name}.so"
    out_so.parent.mkdir(parents=True, exist_ok=True)
    kernel.export_library(str(out_so))
    return str(out_so)


def export_tl_cubin(kernel, name: str) -> str:
    """Compile generated TileLang CUDA source to standalone .cubin for cuLaunchKernel."""
    import tilelang

    cu_path = Path("/tmp/tilelang_cache") / f"{name}_gen.cu"
    cu_path.parent.mkdir(parents=True, exist_ok=True)
    cu_path.write_text(kernel.get_kernel_source(), encoding="utf-8")
    cubin = compile_cubin_from_tl_source(
        name, cu_path, [tilelang.env.TILELANG_TEMPLATE_PATH, tilelang.env.CUTLASS_INCLUDE_DIR]
    )
    return str(cubin)
