import sys
from pathlib import Path

SRC_TL_DIR = Path(__file__).resolve().parents[3] / "src" / "tilelang"
if str(SRC_TL_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_TL_DIR))

from bench_utils import compile_cpp_torch_ext  # noqa: E402

import tvm_ffi

_EXT = None


def get_cpp_hosts():
    """Compile (cached) and return the C++ host module supporting both TVM-FFI .so and .cubin launches."""
    global _EXT
    if _EXT is not None:
        return _EXT
    cpp_path = Path(__file__).resolve().parent / "tl_cpp_hosts.cpp"
    tvm_ffi_inc = tvm_ffi.libinfo.find_include_path()
    tvm_ffi_lib = str(Path(tvm_ffi.libinfo.find_libtvm_ffi()).parent)
    _EXT = compile_cpp_torch_ext(
        "tl_cpp_hosts_ext",
        cpp_path,
        extra_includes=[tvm_ffi_inc, str(cpp_path.parent)],
        extra_ldflags=[
            f"-L{tvm_ffi_lib}",
            "-ltvm_ffi",
            f"-Wl,-rpath,{tvm_ffi_lib}",
            "-L/usr/local/cuda-12.0/lib64",
            "-lcudart",
            "-L/usr/local/cuda-12.0/lib64/stubs",
            "-lcuda",
        ],
    )
    return _EXT
