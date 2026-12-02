import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_utils  # noqa: F401, E402

import tilelang
import tilelang.language as T


@tilelang.jit
def histogram_u8_v2_warp_dyn_tl(grid_x: int = 656, threads: int = 256):
    """Persistent-CTA warp-privatized shared histogram with 16-byte vectorized uint8 loads and T.dynamic('N')."""
    N = T.dynamic("N")
    warps = threads // 32
    vec_elems = threads * 16

    @T.prim_func
    def main(
        Src: T.Tensor((N,), "uint8"),
        Out: T.Tensor((256,), "int32"),
    ):
        with T.Kernel(grid_x, threads=threads) as bx:
            s_hist = T.alloc_shared((warps, 256), "int32")
            pix = T.alloc_local((16,), "uint8")
            bin_acc = T.alloc_local((1,), "int32")

            for s in T.serial(warps):
                for b in T.Parallel(threads):
                    s_hist[s, b] = 0

            stride = grid_x * vec_elems
            full_steps = N // stride
            for step in T.serial(full_steps):
                base = (step * grid_x + bx) * vec_elems
                for tid in T.Parallel(threads):
                    wid = tid // 32
                    for v in T.vectorized(16):
                        pix[v] = Src[base + tid * 16 + v]
                    for v in T.unroll(16):
                        T.atomic_add(s_hist[wid, T.Cast("int32", pix[v])], 1)

            tail_base = (full_steps * grid_x + bx) * vec_elems
            if tail_base < N:
                for i in T.Parallel(vec_elems):
                    idx = tail_base + i
                    if idx < N:
                        T.atomic_add(s_hist[(i % threads) // 32, T.Cast("int32", Src[idx])], 1)

            for b in T.Parallel(threads):
                bin_acc[0] = 0
                for w in T.unroll(warps):
                    bin_acc[0] += s_hist[w, b]
                if bin_acc[0] > 0:
                    T.atomic_add(Out[b], bin_acc[0])

    return main
