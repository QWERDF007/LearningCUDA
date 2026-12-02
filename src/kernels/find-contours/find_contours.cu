#include "common.cuh"
#include <algorithm>
#include <vector>

// CUDA 高性能并行轮廓提取算子 (100% 比特精确对齐 cv2.findContours)：
// 1. 持久化显存 + Pinned Host 工作区 + cudaMemsetAsync(0x7F) 满带宽初始化 owner
// 2. 2D 共享内存邻域编码 + Warp 聚合候选起点压缩
// 3. 自适应双路径周期选举：
//    - Pass 2a (<= 512 步): 单遍快速闭合/早停，零图构建开销 (覆盖 dense70 等绝大多数密集短轮廓)
//    - Pass 2b (> 512 步): 剔除短环边后的超紧凑纯长边图 (E_long << 8*B) 5^k 4-hop 指针跳跃 (L2 驻留)
// 4. Warp 并行 int4 左扫 direct_b + GPU 指针跳跃解析层级 + 单次 Pinned D2H/H2D 传输 (RETR_LIST 全 GPU 零回传)

namespace
{
constexpr int RETR_EXTERNAL_VAL = 0;
constexpr int RETR_LIST_VAL     = 1;
constexpr int RETR_CCOMP_VAL    = 2;
constexpr int RETR_TREE_VAL     = 3;

constexpr int CHAIN_NONE_VAL   = 1;
constexpr int CHAIN_SIMPLE_VAL = 2;

constexpr int32_t INF_KEY   = 0x7F7F7F7F;
constexpr int     FAST_CAP  = 352;

enum ScalarSlot
{
    SC_CAND_CNT  = 0,
    SC_CHANGED   = 1,
    SC_SURV_CNT  = 2,
    SC_LONG_CNT  = 3,
    SC_BID_CNT   = 4,
    SC_EDGE_CNT  = 5,
};

__constant__ int c_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
__constant__ int c_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

__constant__ uint8_t c_next_dir[256 * 8];
bool                 g_lut_initialized = false;

void init_contour_luts()
{
    if (g_lut_initialized)
        return;
    uint8_t h_lut[256 * 8];
    for (int mask = 0; mask < 256; ++mask)
    {
        for (int ss = 0; ss < 8; ++ss)
        {
            uint8_t found = 255;
            if (mask != 0)
            {
                for (int k = 0; k < 8; ++k)
                {
                    const int d = (ss + k) & 7;
                    if ((mask >> d) & 1)
                    {
                        found = static_cast<uint8_t>(d);
                        break;
                    }
                }
            }
            h_lut[mask * 8 + ss] = found;
        }
    }
    cudaMemcpyToSymbol(c_next_dir, h_lut, sizeof(h_lut));
    g_lut_initialized = true;
}

// 持久化显存 + Pinned Host 工作区，避免每帧分配/释放与重复 cudaHostAlloc
struct ContourWorkspace
{
    int32_t *h_pinned_i32 = nullptr;
    size_t   h_pinned_cap = 0;

    std::vector<int32_t> roots;
    std::vector<int32_t> head;
    std::vector<int32_t> next_sib;
    std::vector<int32_t> rank_of;
    std::vector<int32_t> stk;

    void ensure_pinned(const size_t num_i32)
    {
        if (num_i32 <= h_pinned_cap)
            return;
        if (h_pinned_i32)
            cudaFreeHost(h_pinned_i32);
        const size_t new_cap = std::max<size_t>(num_i32, 4096) * 2;
        cudaHostAlloc(&h_pinned_i32, new_cap * sizeof(int32_t), cudaHostAllocDefault);
        h_pinned_cap = new_cap;
    }

    ~ContourWorkspace()
    {
        if (h_pinned_i32)
            cudaFreeHost(h_pinned_i32);
    }
};

ContourWorkspace &get_ws()
{
    static thread_local ContourWorkspace ws;
    return ws;
}

__device__ __forceinline__ bool crossed_dir(const int ss, const int dn, const int target)
{
    return ((target - ss) & 7) < ((dn - ss) & 7);
}

// Kernel 1: 共享内存计算 8-邻域掩码 + Warp 聚合输出候选起点 (owner 由 cudaMemsetAsync 0x7F 初始化)
__global__ void classify_boundary_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ nb_mask_out,
                                         int32_t *__restrict__ cand_keys, int32_t *__restrict__ scalars, const int H,
                                         const int W)
{
    __shared__ uint8_t smem[10][34];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int gx  = blockIdx.x * 32 + tx;
    const int gy  = blockIdx.y * 8 + ty;
    const int tid = ty * 32 + tx;

    for (int i = tid; i < 34 * 10; i += 256)
    {
        const int sy  = i / 34;
        const int sx  = i % 34;
        const int iy  = static_cast<int>(blockIdx.y) * 8 + sy - 1;
        const int ix  = static_cast<int>(blockIdx.x) * 32 + sx - 1;
        uint8_t   val = 0;
        if (ix >= 0 && ix < W && iy >= 0 && iy < H)
            val = __ldg(&src[iy * W + ix]) != 0 ? 1 : 0;
        smem[sy][sx] = val;
    }
    __syncthreads();

    bool cand_outer = false;
    bool cand_hole  = false;

    if (gx < W && gy < H)
    {
        const int sx  = tx + 1;
        const int sy  = ty + 1;
        const int idx = gy * W + gx;

        if (smem[sy][sx] != 0)
        {
            const uint8_t e  = smem[sy][sx + 1];
            const uint8_t ne = smem[sy - 1][sx + 1];
            const uint8_t n  = smem[sy - 1][sx];
            const uint8_t nw = smem[sy - 1][sx - 1];
            const uint8_t w  = smem[sy][sx - 1];
            const uint8_t sw = smem[sy + 1][sx - 1];
            const uint8_t s  = smem[sy + 1][sx];
            const uint8_t se = smem[sy + 1][sx + 1];
            const uint8_t nb_mask =
                static_cast<uint8_t>((e) | (ne << 1) | (n << 2) | (nw << 3) | (w << 4) | (sw << 5) | (s << 6) | (se << 7));
            nb_mask_out[idx] = nb_mask;
            cand_outer       = (w == 0);
            cand_hole        = (e == 0) && (nb_mask != 0);
        }
        else
        {
            nb_mask_out[idx] = 0;
        }
    }

    const unsigned mask_o = __ballot_sync(0xFFFFFFFFu, cand_outer);
    const unsigned mask_h = __ballot_sync(0xFFFFFFFFu, cand_hole);
    const int      cnt_o  = __popc(mask_o);
    const int      cnt_h  = __popc(mask_h);
    const int      total  = cnt_o + cnt_h;
    if (total == 0)
        return;

    int warp_base = 0;
    if (tx == 0)
        warp_base = atomicAdd(&scalars[SC_CAND_CNT], total);
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);

    const unsigned lt_mask = (1u << tx) - 1u;
    const int      idx     = gy * W + gx;
    if (cand_outer)
        cand_keys[warp_base + __popc(mask_o & lt_mask)] = (idx << 1);
    if (cand_hole)
        cand_keys[warp_base + cnt_o + __popc(mask_h & lt_mask)] = (idx << 1) | 1;
}

// Pass 2a: 自适应快速选举（仅追踪至多 FAST_CAP=512 步，超长轮廓交由纯长边图 Pass 2b 指针跳跃）
// alive 状态: 0=已淘汰, 1=短轮廓胜出 (<=512), 2=待定超长轮廓 (>512)
__global__ void trace_elect_fast_kernel(const int32_t *__restrict__ cand_keys,
                                        const uint8_t *__restrict__ nb_mask_arr, int32_t *__restrict__ cand_len_none,
                                        int32_t *__restrict__ cand_len_simple, uint8_t *__restrict__ cand_dlast,
                                        uint8_t *__restrict__ cand_alive, int32_t *__restrict__ scalars,
                                        const int num_cands, const int W)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_cands)
        return;

    const int32_t key0    = cand_keys[tid];
    const int     idx0    = key0 >> 1;
    const int     is_hole = key0 & 1;
    const int     x0      = idx0 % W;
    const int     y0      = idx0 / W;
    const uint8_t m0      = __ldg(&nb_mask_arr[idx0]);

    if (m0 == 0)
    {
        cand_len_none[tid]   = 1;
        cand_len_simple[tid] = 1;
        cand_dlast[tid]      = 0;
        cand_alive[tid]      = 1;
        return;
    }

    const int s0     = is_hole ? 0 : 4;
    const int d0     = c_next_dir[static_cast<int>(m0) * 8 + ((s0 + 1) & 7)];
    const int firstX = x0 + c_dx[d0];
    const int firstY = y0 + c_dy[d0];

    int x = firstX, y = firstY, d_in = d0;
    int len_none   = 1;
    int len_simple = 0;
    int prev_d     = d0;

    while (len_none <= FAST_CAP)
    {
        const int     idx = y * W + x;
        const uint8_t m   = __ldg(&nb_mask_arr[idx]);
        const int     ss  = (d_in + 5) & 7;
        const int     dn  = c_next_dir[static_cast<int>(m) * 8 + ss];

        const bool wz = crossed_dir(ss, dn, 4);
        const bool ez = crossed_dir(ss, dn, 0);
        if (wz && ((idx << 1) < key0))
        {
            cand_alive[tid] = 0;
            return;
        }
        if (ez && (((idx << 1) | 1) < key0))
        {
            cand_alive[tid] = 0;
            return;
        }

        const int nx = x + c_dx[dn];
        const int ny = y + c_dy[dn];
        if (x == x0 && y == y0 && nx == firstX && ny == firstY)
        {
            if (d_in != d0)
                ++len_simple;
            cand_len_none[tid]   = len_none;
            cand_len_simple[tid] = len_simple > 0 ? len_simple : 1;
            cand_dlast[tid]      = static_cast<uint8_t>(d_in);
            cand_alive[tid]      = 1;
            return;
        }

        ++len_none;
        if (dn != prev_d)
        {
            ++len_simple;
            prev_d = dn;
        }
        x    = nx;
        y    = ny;
        d_in = dn;
    }

    cand_alive[tid] = 2;
    atomicAdd(&scalars[SC_LONG_CNT], 1);
}

// ------------------ Pass 2b: 纯长边紧凑边界图 (E_long << 8*B) O(log L) 指针跳跃 ------------------

// 标记所有 <= FAST_CAP 短环上的有向状态 (idx, d_in)，从 Pass 2b 图中彻底剔除
__global__ void mark_short_edges_kernel(const int32_t *__restrict__ cand_keys, const uint8_t *__restrict__ cand_alive,
                                        const uint8_t *__restrict__ nb_mask_arr, uint32_t *__restrict__ short_dir_u32,
                                        const int num_cands, const int W)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_cands || cand_alive[tid] != 1)
        return;

    const int32_t key0    = cand_keys[tid];
    const int     idx0    = key0 >> 1;
    const int     is_hole = key0 & 1;
    const int     x0      = idx0 % W;
    const int     y0      = idx0 / W;
    const uint8_t m0      = __ldg(&nb_mask_arr[idx0]);
    if (m0 == 0)
        return;

    const int s0     = is_hole ? 0 : 4;
    const int d0     = c_next_dir[static_cast<int>(m0) * 8 + ((s0 + 1) & 7)];
    const int firstX = x0 + c_dx[d0];
    const int firstY = y0 + c_dy[d0];

    int x = firstX, y = firstY, d_in = d0;
    for (int step = 0; step < FAST_CAP; ++step)
    {
        const int     idx = y * W + x;
        const uint8_t m   = __ldg(&nb_mask_arr[idx]);
        const int     ss  = (d_in + 5) & 7;
        const int     dn  = c_next_dir[static_cast<int>(m) * 8 + ss];
        atomicOr(&short_dir_u32[idx >> 2], 1u << (((idx & 3) << 3) + d_in));
        const int nx = x + c_dx[dn];
        const int ny = y + c_dy[dn];
        if (x == x0 && y == y0 && nx == firstX && ny == firstY)
            return;
        x    = nx;
        y    = ny;
        d_in = dn;
    }
}

__global__ void build_bid_kernel(const uint8_t *__restrict__ nb_mask_arr, int32_t *__restrict__ px_to_bid,
                                 int32_t *__restrict__ bid_to_px, int32_t *__restrict__ scalars, const int N)
{
    const int      idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int      lane   = threadIdx.x & 31;
    bool           is_bnd = false;
    if (idx < N)
    {
        const uint8_t m = __ldg(&nb_mask_arr[idx]);
        is_bnd          = (m != 0) && ((m & 0x55) != 0x55);
        if (!is_bnd)
            px_to_bid[idx] = -1;
    }

    const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_bnd);
    if (mask == 0)
        return;

    int warp_base = 0;
    if (lane == 0)
        warp_base = atomicAdd(&scalars[SC_BID_CNT], __popc(mask));
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);

    if (is_bnd)
    {
        const int bid  = warp_base + __popc(mask & ((1u << lane) - 1u));
        px_to_bid[idx] = bid;
        bid_to_px[bid] = idx;
    }
}

__global__ void count_long_edges_kernel(const int32_t *__restrict__ bid_to_px, const int32_t *__restrict__ px_to_bid,
                                        const uint8_t *__restrict__ nb_mask_arr,
                                        const uint32_t *__restrict__ short_dir_u32, int32_t *__restrict__ state_to_eid,
                                        int32_t *__restrict__ scalars, const int num_states, const int W)
{
    const int s    = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    bool      keep = false;

    if (s < num_states)
    {
        const int      bid     = s >> 3;
        const int      d_in    = s & 7;
        const int      idx     = bid_to_px[bid];
        const uint32_t sd_word = __ldg(&short_dir_u32[idx >> 2]);
        const uint8_t  sd      = static_cast<uint8_t>((sd_word >> ((idx & 3) << 3)) & 0xFFu);

        if (((sd >> d_in) & 1) == 0)
        {
            const uint8_t m      = __ldg(&nb_mask_arr[idx]);
            const int     back_d = (d_in + 4) & 7;
            if (((m >> back_d) & 1) != 0)
            {
                const int x       = idx % W;
                const int y       = idx / W;
                const int px_prev = (y + c_dy[back_d]) * W + (x + c_dx[back_d]);
                if (__ldg(&px_to_bid[px_prev]) >= 0)
                {
                    const int ss   = (d_in + 5) & 7;
                    const int dn   = c_next_dir[static_cast<int>(m) * 8 + ss];
                    const int nbid = __ldg(&px_to_bid[(y + c_dy[dn]) * W + (x + c_dx[dn])]);
                    if (nbid >= 0)
                        keep = true;
                }
            }
        }
        if (!keep)
            state_to_eid[s] = -1;
    }

    const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask == 0)
        return;

    int warp_base = 0;
    if (lane == 0)
        warp_base = atomicAdd(&scalars[SC_EDGE_CNT], __popc(mask));
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);

    if (keep)
        state_to_eid[s] = warp_base + __popc(mask & ((1u << lane) - 1u));
}

__global__ void fill_edge_to_state_kernel(const int32_t *__restrict__ state_to_eid,
                                          int32_t *__restrict__ edge_to_state, const int num_states)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_states)
        return;
    const int32_t eid = state_to_eid[s];
    if (eid >= 0)
        edge_to_state[eid] = s;
}

__global__ void init_long_edges_kernel(const int32_t *__restrict__ edge_to_state,
                                       const int32_t *__restrict__ state_to_eid, const int32_t *__restrict__ bid_to_px,
                                       const int32_t *__restrict__ px_to_bid, const uint8_t *__restrict__ nb_mask_arr,
                                       int32_t *__restrict__ nxt, int32_t *__restrict__ prev_orig,
                                       int32_t *__restrict__ min_key, int32_t *__restrict__ pfx_none,
                                       int32_t *__restrict__ pfx_simp, int32_t *__restrict__ pfx_cand,
                                       uint8_t *__restrict__ edge_ez, const int E_long, const int W)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_long)
        return;

    const int     s      = edge_to_state[e];
    const int     d_in   = s & 7;
    const int     idx    = bid_to_px[s >> 3];
    const int     x      = idx % W;
    const int     y      = idx / W;
    const uint8_t m      = __ldg(&nb_mask_arr[idx]);
    const int     ss     = (d_in + 5) & 7;
    const int     dn     = c_next_dir[static_cast<int>(m) * 8 + ss];
    const int     nbid   = __ldg(&px_to_bid[(y + c_dy[dn]) * W + (x + c_dx[dn])]);
    const int     next_s = (nbid << 3) | dn;
    const int     next_e = __ldg(&state_to_eid[next_s]);

    const bool wz = crossed_dir(ss, dn, 4);
    const bool ez = crossed_dir(ss, dn, 0);

    nxt[e] = next_e;
    if (next_e >= 0)
        prev_orig[next_e] = e;
    min_key[e]  = wz ? (idx << 1) : (ez ? ((idx << 1) | 1) : INF_KEY);
    pfx_none[e] = 1;
    pfx_simp[e] = (dn != d_in) ? 1 : 0;
    pfx_cand[e] = -1;
    edge_ez[e]  = ez ? 1 : 0;
}

// 5^k (4-hop) 周期最小键跳跃：约 6~8 轮即可收敛到整个闭环的全局最小候选键
__global__ void pj_cycle_min_kernel(const int32_t *__restrict__ nxt_in, const int32_t *__restrict__ min_in,
                                    int32_t *__restrict__ nxt_out, int32_t *__restrict__ min_out, const int num_states)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_states)
        return;

    int32_t r = nxt_in[s];
    int32_t mk = min_in[s];
#pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        if (r < 0)
            break;
        const int32_t rmk = min_in[r];
        if (rmk < mk)
            mk = rmk;
        r = nxt_in[r];
    }
    nxt_out[s] = r;
    min_out[s] = mk;
}

// 为 alive==2 的长轮廓候选判定是否为真正环首；若是则设 cand_alive=1 并在 e0 处切断线性前驱链
__global__ void elect_long_roots_kernel(const int32_t *__restrict__ cand_keys, const uint8_t *__restrict__ nb_mask_arr,
                                        const int32_t *__restrict__ px_to_bid, const int32_t *__restrict__ state_to_eid,
                                        const int32_t *__restrict__ prev_orig, const int32_t *__restrict__ cycle_min_key,
                                        uint8_t *__restrict__ cand_alive, int32_t *__restrict__ pfx_prev,
                                        int32_t *__restrict__ pfx_cand, int32_t *__restrict__ cand_s0,
                                        int32_t *__restrict__ scalars, const int num_cands, const int W)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_cands || cand_alive[tid] != 2)
        return;

    const int32_t key0    = cand_keys[tid];
    const int     idx0    = key0 >> 1;
    const int     is_hole = key0 & 1;
    const int     x0      = idx0 % W;
    const int     y0      = idx0 / W;
    const uint8_t m0      = __ldg(&nb_mask_arr[idx0]);

    const int s0_dir = is_hole ? 0 : 4;
    const int d0     = c_next_dir[static_cast<int>(m0) * 8 + ((s0_dir + 1) & 7)];
    const int firstX = x0 + c_dx[d0];
    const int firstY = y0 + c_dy[d0];
    const int s1     = (__ldg(&px_to_bid[firstY * W + firstX]) << 3) | d0;
    const int e1     = __ldg(&state_to_eid[s1]);
    if (e1 < 0)
    {
        cand_alive[tid] = 0;
        cand_s0[tid]    = -1;
        return;
    }
    const int e0 = prev_orig[e1];

    if (e0 >= 0 && cycle_min_key[e0] == key0)
    {
        cand_alive[tid] = 1;
        cand_s0[tid]    = e0;
        pfx_prev[e0]    = -1;
        pfx_cand[e0]    = tid;
        atomicAdd(&scalars[SC_CHANGED], 1);
    }
    else
    {
        cand_alive[tid] = 0;
        cand_s0[tid]    = -1;
    }
}

// 5^k (4-hop) 线性前缀跳跃：同步求得长轮廓总长 + 每个状态相对起点的精确坐标偏移 + 所属 cand_id
__global__ void pj_prefix_sum_kernel(const int32_t *__restrict__ prev_in, const int32_t *__restrict__ none_in,
                                     const int32_t *__restrict__ simp_in, const int32_t *__restrict__ cand_in,
                                     int32_t *__restrict__ prev_out, int32_t *__restrict__ none_out,
                                     int32_t *__restrict__ simp_out, int32_t *__restrict__ cand_out,
                                     int32_t *__restrict__ scalars, const int num_states)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_states)
        return;

    int32_t r  = prev_in[s];
    int32_t an = none_in[s];
    int32_t as = simp_in[s];
    int32_t ac = cand_in[s];
#pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        if (r < 0)
            break;
        an += none_in[r];
        as += simp_in[r];
        const int32_t rc = cand_in[r];
        if (rc >= 0)
            ac = rc;
        r = prev_in[r];
    }
    prev_out[s] = r;
    none_out[s] = an;
    simp_out[s] = as;
    cand_out[s] = ac;
    if (r >= 0)
        atomicExch(&scalars[SC_CHANGED], 1);
}

// 回填长轮廓候选的长度与 d_last (由链尾 edge=prev_orig[e0] 直接读出前缀和!)
__global__ void finalize_long_cands_kernel(const int32_t *__restrict__ cand_s0, const int32_t *__restrict__ edge_to_state,
                                           const int32_t *__restrict__ prev_orig, const int32_t *__restrict__ pfx_none,
                                           const int32_t *__restrict__ pfx_simp, uint8_t *__restrict__ cand_alive,
                                           int32_t *__restrict__ cand_len_none, int32_t *__restrict__ cand_len_simple,
                                           uint8_t *__restrict__ cand_dlast, const int num_cands)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_cands || cand_alive[tid] == 0)
        return;
    const int e0 = cand_s0[tid];
    if (e0 < 0)
        return;

    const int tail_e     = prev_orig[e0];
    const int ln         = pfx_none[tail_e];
    const int ls         = pfx_simp[tail_e];
    cand_len_none[tid]   = ln;
    cand_len_simple[tid] = ls > 0 ? ls : 1;
    cand_dlast[tid]      = static_cast<uint8_t>(edge_to_state[e0] & 7);
}

// ------------------ Kernel 3: owner_px / owner_ez 标记与固定点消歧 ------------------

// 短轮廓（<= FAST_CAP 步）由单个线程直接标记 owner
__global__ void mark_owner_short_kernel(const int32_t *__restrict__ cand_keys, const uint8_t *__restrict__ cand_alive,
                                        const int32_t *__restrict__ cand_len_none,
                                        const uint8_t *__restrict__ nb_mask_arr, int32_t *__restrict__ owner_px,
                                        int32_t *__restrict__ owner_ez, const int num_cands, const int W)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_cands || cand_alive[tid] == 0 || cand_len_none[tid] > FAST_CAP)
        return;

    const int32_t key0    = cand_keys[tid];
    const int     idx0    = key0 >> 1;
    const int     is_hole = key0 & 1;
    const int     x0      = idx0 % W;
    const int     y0      = idx0 / W;
    const uint8_t m0      = __ldg(&nb_mask_arr[idx0]);

    if (m0 == 0)
    {
        atomicMin(&owner_px[idx0], key0);
        atomicMin(&owner_ez[idx0], key0);
        return;
    }

    const int  s0     = is_hole ? 0 : 4;
    const int  d0     = c_next_dir[static_cast<int>(m0) * 8 + ((s0 + 1) & 7)];
    const bool ez0    = crossed_dir(s0, d0, 0);
    atomicMin(&owner_px[idx0], key0);
    if (ez0)
        atomicMin(&owner_ez[idx0], key0);

    const int firstX = x0 + c_dx[d0];
    const int firstY = y0 + c_dy[d0];
    int       x = firstX, y = firstY, d_in = d0;
    for (int step = 0; step < FAST_CAP; ++step)
    {
        const int     idx = y * W + x;
        const uint8_t m   = __ldg(&nb_mask_arr[idx]);
        const int     ss  = (d_in + 5) & 7;
        const int     dn  = c_next_dir[static_cast<int>(m) * 8 + ss];
        const bool    ez  = crossed_dir(ss, dn, 0);
        const int     nx  = x + c_dx[dn];
        const int     ny  = y + c_dy[dn];
        if (x == x0 && y == y0 && nx == firstX && ny == firstY)
        {
            if (ez)
                atomicMin(&owner_ez[idx], key0);
            return;
        }
        atomicMin(&owner_px[idx], key0);
        if (ez)
            atomicMin(&owner_ez[idx], key0);
        x    = nx;
        y    = ny;
        d_in = dn;
    }
}

// 超长轮廓（> MID_CAP 步）：所有紧凑长边 O(1) 并行同时写入 owner_px / owner_ez！
__global__ void mark_owner_long_states_kernel(const int32_t *__restrict__ pfx_cand, const uint8_t *__restrict__ edge_ez,
                                              const int32_t *__restrict__ edge_to_state,
                                              const int32_t *__restrict__ bid_to_px,
                                              const int32_t *__restrict__ cand_keys,
                                              const uint8_t *__restrict__ cand_alive, int32_t *__restrict__ owner_px,
                                              int32_t *__restrict__ owner_ez, const int E_long)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_long)
        return;

    const int32_t cid = pfx_cand[e];
    if (cid < 0 || cand_alive[cid] == 0)
        return;

    const int32_t key0 = cand_keys[cid];
    const int     s    = edge_to_state[e];
    const int     idx  = bid_to_px[s >> 3];
    atomicMin(&owner_px[idx], key0);
    if (edge_ez[e])
        atomicMin(&owner_ez[idx], key0);
}

__global__ void filter_leaders_kernel(const int32_t *__restrict__ cand_keys, const int32_t *__restrict__ owner_px,
                                      const int32_t *__restrict__ owner_ez, uint8_t *__restrict__ cand_alive,
                                      int32_t *__restrict__ scalars, const int num_cands)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_cands || cand_alive[tid] == 0)
        return;

    const int32_t key0    = cand_keys[tid];
    const int     idx0    = key0 >> 1;
    const int     is_hole = key0 & 1;
    const int32_t opx     = __ldg(&owner_px[idx0]);
    const int32_t oez     = __ldg(&owner_ez[idx0]);

    const bool ok = (!is_hole && opx == key0) || (is_hole && oez == key0 && opx != (idx0 << 1));
    if (!ok)
    {
        cand_alive[tid] = 0;
        atomicExch(&scalars[SC_CHANGED], 1);
    }
}

__global__ void compact_survivors_kernel(const int32_t *__restrict__ cand_keys, const int32_t *__restrict__ len_none,
                                         const int32_t *__restrict__ len_simple, const uint8_t *__restrict__ cand_alive,
                                         int32_t *__restrict__ out_keys, int32_t *__restrict__ out_cand_ids,
                                         int32_t *__restrict__ out_len_none, int32_t *__restrict__ out_len_simple,
                                         int32_t *__restrict__ scalars, const int num_cands)
{
    const int      tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int      lane = threadIdx.x & 31;
    const bool     keep = (tid < num_cands) && (cand_alive[tid] != 0);
    const unsigned m    = __ballot_sync(0xFFFFFFFFu, keep);
    if (m == 0)
        return;

    int warp_base = 0;
    if (lane == 0)
        warp_base = atomicAdd(&scalars[SC_SURV_CNT], __popc(m));
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);

    if (keep)
    {
        const int pos       = warp_base + __popc(m & ((1u << lane) - 1u));
        out_keys[pos]       = cand_keys[tid];
        out_cand_ids[pos]   = tid;
        out_len_none[pos]   = len_none[tid];
        out_len_simple[pos] = len_simple[tid];
    }
}

// ------------------ Parent 查找与 GPU 指针跳跃解析层级 ------------------

__device__ __forceinline__ int binary_search_key(const int32_t *__restrict__ sorted_keys, const int hi_excl,
                                                 const int32_t target)
{
    int lo = 0, hi = hi_excl - 1;
    while (lo <= hi)
    {
        const int     mid = lo + ((hi - lo) >> 1);
        const int32_t mk  = __ldg(&sorted_keys[mid]);
        if (mk == target)
            return mid;
        if (mk < target)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

// 优化 C: Warp 并行 (32 threads/contour) + int4 向量化左扫 (num_surv <= 4096 时启用，全 SM 并发)
__global__ void find_direct_border_warp_kernel(const int32_t *__restrict__ sorted_keys,
                                               const int32_t *__restrict__ owner_px,
                                               const int32_t *__restrict__ owner_ez, int32_t *__restrict__ direct_b,
                                               const int num_surv, const int W)
{
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (global_warp >= num_surv)
        return;

    const int     lane    = threadIdx.x & 31;
    const int     cid     = global_warp;
    const int32_t k       = sorted_keys[cid];
    const int     idx0    = k >> 1;
    const int     is_hole = k & 1;
    const int     y0      = idx0 / W;
    const int     x0      = idx0 % W;

    if (is_hole && __ldg(&owner_px[idx0]) < k)
    {
        if (lane == 0)
            direct_b[cid] = binary_search_key(sorted_keys, cid, __ldg(&owner_px[idx0]));
        return;
    }

    const int row_base = y0 * W;
    int32_t   b_key    = INF_KEY;

    // 每次每 lane 扫描 4 像素，一个 warp 覆盖 128 像素，从 x0-1 向左推进
    for (int chunk_end = x0 - 1; chunk_end >= 0; chunk_end -= 128)
    {
        const int lx_hi  = chunk_end - lane * 4;
        int       hit_lx = -1;
        if (lx_hi >= 3 && ((row_base + lx_hi - 3) & 3) == 0)
        {
            const int4 v4 = *reinterpret_cast<const int4 *>(&owner_px[row_base + lx_hi - 3]);
            if (v4.w < k || v4.z < k || v4.y < k || v4.x < k)
                hit_lx = (v4.w < k) ? lx_hi : (v4.z < k) ? (lx_hi - 1) : (v4.y < k) ? (lx_hi - 2) : (lx_hi - 3);
        }
        else if (lx_hi >= 0)
        {
            const int lo = max(0, lx_hi - 3);
            for (int lx = lx_hi; lx >= lo; --lx)
            {
                if (__ldg(&owner_px[row_base + lx]) < k)
                {
                    hit_lx = lx;
                    break;
                }
            }
        }

        const unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, hit_lx >= 0);
        if (hit_mask != 0)
        {
            const int win_lane = __ffs(hit_mask) - 1; // lane 0 在最右侧
            const int win_lx   = __shfl_sync(0xFFFFFFFFu, hit_lx, win_lane);
            if (lane == 0)
            {
                const int32_t px_k = __ldg(&owner_px[row_base + win_lx]);
                const int32_t ez_k = __ldg(&owner_ez[row_base + win_lx]);
                b_key              = (ez_k < k) ? ez_k : px_k;
            }
            break;
        }
    }

    if (lane == 0)
        direct_b[cid] = (b_key == INF_KEY) ? -1 : binary_search_key(sorted_keys, cid, b_key);
}

// 大轮廓数 (> 4096) 时每线程负责 1 条轮廓 (向量化 int4 扫描)
__global__ void find_direct_border_thread_kernel(const int32_t *__restrict__ sorted_keys,
                                                 const int32_t *__restrict__ owner_px,
                                                 const int32_t *__restrict__ owner_ez, int32_t *__restrict__ direct_b,
                                                 const int num_surv, const int W)
{
    const int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_surv)
        return;

    const int32_t k       = sorted_keys[cid];
    const int     idx0    = k >> 1;
    const int     is_hole = k & 1;
    const int     y0      = idx0 / W;
    const int     x0      = idx0 % W;

    int32_t b_key = INF_KEY;
    if (is_hole && __ldg(&owner_px[idx0]) < k)
        b_key = __ldg(&owner_px[idx0]);

    if (b_key == INF_KEY)
    {
        const int row_base = y0 * W;
        int       lx       = x0 - 1;
        while (lx >= 0 && ((row_base + lx + 1) & 3) != 0)
        {
            const int32_t px_k = __ldg(&owner_px[row_base + lx]);
            if (px_k < k)
            {
                const int32_t ez_k = __ldg(&owner_ez[row_base + lx]);
                b_key              = (ez_k < k) ? ez_k : px_k;
                break;
            }
            --lx;
        }
        if (b_key == INF_KEY)
        {
            while (lx >= 3)
            {
                const int4 v4 = *reinterpret_cast<const int4 *>(&owner_px[row_base + lx - 3]);
                if (v4.w < k || v4.z < k || v4.y < k || v4.x < k)
                {
                    const int     hit_lx = (v4.w < k) ? lx : (v4.z < k) ? (lx - 1) : (v4.y < k) ? (lx - 2) : (lx - 3);
                    const int32_t px_k   = __ldg(&owner_px[row_base + hit_lx]);
                    const int32_t ez_k   = __ldg(&owner_ez[row_base + hit_lx]);
                    b_key                = (ez_k < k) ? ez_k : px_k;
                    break;
                }
                lx -= 4;
            }
            while (b_key == INF_KEY && lx >= 0)
            {
                const int32_t px_k = __ldg(&owner_px[row_base + lx]);
                if (px_k < k)
                {
                    const int32_t ez_k = __ldg(&owner_ez[row_base + lx]);
                    b_key              = (ez_k < k) ? ez_k : px_k;
                    break;
                }
                --lx;
            }
        }
    }

    direct_b[cid] = (b_key == INF_KEY) ? -1 : binary_search_key(sorted_keys, cid, b_key);
}

__global__ void init_parent_resolve_kernel(const int32_t *__restrict__ sorted_keys,
                                           const int32_t *__restrict__ direct_b, int32_t *__restrict__ parent,
                                           int32_t *__restrict__ jump, uint8_t *__restrict__ done,
                                           int32_t *__restrict__ scalars, const int num_surv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_surv)
        return;

    const int32_t b = direct_b[i];
    if (b < 0)
    {
        parent[i] = -1;
        jump[i]   = -1;
        done[i]   = 1;
        return;
    }
    if ((sorted_keys[i] & 1) != (sorted_keys[b] & 1))
    {
        parent[i] = b;
        jump[i]   = -1;
        done[i]   = 1;
    }
    else
    {
        jump[i] = b;
        done[i] = 0;
        atomicExch(&scalars[SC_CHANGED], 1);
    }
}

__global__ void step_parent_resolve_kernel(int32_t *__restrict__ parent, int32_t *__restrict__ jump,
                                           uint8_t *__restrict__ done, int32_t *__restrict__ scalars, const int num_surv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_surv || done[i])
        return;

    const int32_t j = jump[i];
    if (j < 0)
    {
        parent[i] = -1;
        done[i]   = 1;
        return;
    }
    if (done[j])
    {
        parent[i] = parent[j];
        done[i]   = 1;
    }
    else
    {
        jump[i] = jump[j];
        atomicExch(&scalars[SC_CHANGED], 1);
    }
}

// ------------------ Kernel 4: 写出坐标点 ------------------

// 短轮廓（<= FAST_CAP 步）：1 线程直接写出整条轮廓
__global__ void write_contour_short_exact_kernel(
    const int32_t *__restrict__ out_cand_ids, const int32_t *__restrict__ cand_keys,
    const int32_t *__restrict__ cand_len_none, const uint8_t *__restrict__ cand_dlast,
    const int32_t *__restrict__ out_offsets, const uint8_t *__restrict__ nb_mask_arr, int32_t *__restrict__ out_pts,
    int32_t *__restrict__ cand_to_oid, const int num_out, const int W, const int method)
{
    const int oid = blockIdx.x * blockDim.x + threadIdx.x;
    if (oid >= num_out)
        return;

    const int32_t cid = out_cand_ids[oid];
    cand_to_oid[cid]  = oid;
    if (cand_len_none[cid] > FAST_CAP)
        return;

    const int32_t key0    = cand_keys[cid];
    const int     idx0    = key0 >> 1;
    const int     is_hole = key0 & 1;
    const int     x0      = idx0 % W;
    const int     y0      = idx0 / W;
    const int     base    = out_offsets[oid];
    const uint8_t m0      = __ldg(&nb_mask_arr[idx0]);

    int2 *dst = reinterpret_cast<int2 *>(out_pts) + base;
    if (m0 == 0)
    {
        dst[0] = make_int2(x0, y0);
        return;
    }

    const int s0     = is_hole ? 0 : 4;
    const int d0     = c_next_dir[static_cast<int>(m0) * 8 + ((s0 + 1) & 7)];
    const int firstX = x0 + c_dx[d0];
    const int firstY = y0 + c_dy[d0];
    const int d_last = static_cast<int>(cand_dlast[cid]);

    int write_pos = 0;
    if (method == CHAIN_NONE_VAL || d0 != d_last)
        dst[write_pos++] = make_int2(x0, y0);

    const int expected_end = out_offsets[oid + 1] - base;
    int       x = firstX, y = firstY, d_in = d0, prev_d = d0;
    for (int step = 0; step < FAST_CAP; ++step)
    {
        const int     idx = y * W + x;
        const uint8_t m   = __ldg(&nb_mask_arr[idx]);
        const int     ss  = (d_in + 5) & 7;
        const int     dn  = c_next_dir[static_cast<int>(m) * 8 + ss];
        const int     nx  = x + c_dx[dn];
        const int     ny  = y + c_dy[dn];
        if (x == x0 && y == y0 && nx == firstX && ny == firstY)
            return;

        if (method == CHAIN_NONE_VAL || dn != prev_d)
        {
            if (write_pos < expected_end)
                dst[write_pos++] = make_int2(x, y);
            prev_d = dn;
        }
        x    = nx;
        y    = ny;
        d_in = dn;
    }
}

// 超长轮廓 (> MID_CAP 步)：所有紧凑长边 O(1) 同时将坐标直接写到准确偏移位置！
__global__ void write_contour_long_states_kernel(const int32_t *__restrict__ pfx_cand,
                                                 const int32_t *__restrict__ pfx_none,
                                                 const int32_t *__restrict__ pfx_simp,
                                                 const int32_t *__restrict__ cand_to_oid,
                                                 const int32_t *__restrict__ out_offsets,
                                                 const int32_t *__restrict__ edge_to_state,
                                                 const int32_t *__restrict__ bid_to_px,
                                                 const uint8_t *__restrict__ nb_mask_arr,
                                                 int32_t *__restrict__ out_pts, const int E_long, const int W,
                                                 const int method)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_long)
        return;

    const int32_t cid = pfx_cand[e];
    if (cid < 0)
        return;
    const int32_t oid = cand_to_oid[cid];
    if (oid < 0)
        return;

    const int s   = edge_to_state[e];
    const int idx = bid_to_px[s >> 3];
    if (method == CHAIN_SIMPLE_VAL)
    {
        const int     d_in = s & 7;
        const uint8_t m    = __ldg(&nb_mask_arr[idx]);
        const int     dn   = c_next_dir[static_cast<int>(m) * 8 + ((d_in + 5) & 7)];
        if (dn == d_in)
            return;
    }

    const int local_pos = (method == CHAIN_NONE_VAL) ? (pfx_none[e] - 1) : (pfx_simp[e] - 1);
    const int out_pos   = out_offsets[oid] + local_pos;
    reinterpret_cast<int2 *>(out_pts)[out_pos] = make_int2(idx % W, idx / W);
}

// ------------------ 扁平化 DFS 构建树层级 ------------------

void build_hierarchy_dfs_flat(ContourWorkspace &ws, const int num_surv, const int mode, const int32_t *h_keys,
                              const int32_t *h_cand_ids, const int32_t *h_parent, const int32_t *h_lens,
                              int32_t *out_cand_ids, int32_t *out_offsets, int32_t *out_hier, int &num_out,
                              int &total_pts)
{
    if (mode == RETR_EXTERNAL_VAL)
    {
        int cnt = 0, off = 0;
        for (int i = num_surv - 1; i >= 0; --i)
        {
            if (h_parent[i] == -1)
            {
                out_cand_ids[cnt]    = h_cand_ids[i];
                out_offsets[cnt]     = off;
                off += h_lens[i];
                out_hier[cnt * 4 + 0] = -1;
                out_hier[cnt * 4 + 1] = (cnt > 0) ? (cnt - 1) : -1;
                out_hier[cnt * 4 + 2] = -1;
                out_hier[cnt * 4 + 3] = -1;
                ++cnt;
            }
        }
        for (int r = 0; r < cnt - 1; ++r) out_hier[r * 4 + 0] = r + 1;
        out_offsets[cnt] = off;
        num_out          = cnt;
        total_pts        = off;
        return;
    }

    // 复用 ContourWorkspace 主机端缓存，零堆分配，单遍 DFS 同步写出 out_cand_ids / out_offsets
    auto &roots    = ws.roots;
    auto &head     = ws.head;
    auto &next_sib = ws.next_sib;
    auto &rank_of  = ws.rank_of;
    auto &stk      = ws.stk;

    roots.clear();
    head.assign(num_surv, -1);
    next_sib.assign(num_surv, -1);
    rank_of.resize(num_surv);

    const bool is_ccomp = (mode == RETR_CCOMP_VAL);
    for (int i = 0; i < num_surv; ++i)
    {
        const int p = (is_ccomp && (h_keys[i] & 1) == 0) ? -1 : h_parent[i];
        if (p == -1)
        {
            roots.push_back(i);
        }
        else
        {
            next_sib[i] = head[p];
            head[p]     = i;
        }
    }

    stk.assign(roots.begin(), roots.end());
    int r_out = 0;
    int off   = 0;

    while (!stk.empty())
    {
        const int u = stk.back();
        stk.pop_back();
        rank_of[u]          = r_out;
        out_cand_ids[r_out] = h_cand_ids[u];
        out_offsets[r_out]  = off;
        off += h_lens[u];
        ++r_out;

        int cnt = 0;
        for (int c = head[u]; c != -1; c = next_sib[c]) ++cnt;
        if (cnt > 0)
        {
            const size_t old_sz = stk.size();
            stk.resize(old_sz + cnt);
            int k = 0;
            for (int c = head[u]; c != -1; c = next_sib[c])
            {
                stk[old_sz + cnt - 1 - k] = c;
                ++k;
            }
        }
    }
    out_offsets[num_surv] = off;

    const int nr = static_cast<int>(roots.size());
    for (int j = 0; j < nr; ++j)
    {
        const int u          = roots[nr - 1 - j];
        const int ru         = rank_of[u];
        out_hier[ru * 4 + 0] = (j + 1 < nr) ? rank_of[roots[nr - 2 - j]] : -1;
        out_hier[ru * 4 + 1] = (j > 0) ? rank_of[roots[nr - j]] : -1;
        out_hier[ru * 4 + 2] = (head[u] != -1) ? rank_of[head[u]] : -1;
        out_hier[ru * 4 + 3] = -1;
    }

    for (int u = 0; u < num_surv; ++u)
    {
        if (head[u] == -1)
            continue;
        const int ru   = rank_of[u];
        int       prev = -1;
        for (int c = head[u]; c != -1; c = next_sib[c])
        {
            const int rc         = rank_of[c];
            const int nxt        = next_sib[c];
            out_hier[rc * 4 + 0] = (nxt != -1) ? rank_of[nxt] : -1;
            out_hier[rc * 4 + 1] = prev;
            out_hier[rc * 4 + 2] = (head[c] != -1) ? rank_of[head[c]] : -1;
            out_hier[rc * 4 + 3] = ru;
            prev                 = rc;
        }
    }

    num_out   = num_surv;
    total_pts = off;
}
} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> find_contours(torch::Tensor src, const int mode,
                                                                      const int method)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    TORCH_CHECK(src.dim() == 2, "src must be a 2D HxW uint8 tensor")
    TORCH_CHECK(mode >= RETR_EXTERNAL_VAL && mode <= RETR_TREE_VAL, "invalid mode")
    TORCH_CHECK(method == CHAIN_NONE_VAL || method == CHAIN_SIMPLE_VAL, "method must be CHAIN_APPROX_NONE or SIMPLE")

    init_contour_luts();
    ContourWorkspace &ws = get_ws();

    const int H = static_cast<int>(src.size(0));
    const int W = static_cast<int>(src.size(1));
    const int N = H * W;

    auto opts_u8_gpu  = torch::TensorOptions().dtype(torch::kUInt8).device(src.device());
    auto opts_i32_gpu = torch::TensorOptions().dtype(torch::kInt32).device(src.device());
    auto opts_i32_cpu = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);

    if (N == 0)
    {
        return std::make_tuple(torch::empty({0, 2}, opts_i32_gpu), torch::zeros({1}, opts_i32_cpu),
                               torch::empty({0, 4}, opts_i32_cpu));
    }

    auto d_nb_mask   = torch::empty({N}, opts_u8_gpu);
    auto d_owner_px  = torch::empty({N}, opts_i32_gpu);
    auto d_owner_ez  = torch::empty({N}, opts_i32_gpu);
    auto d_cand_keys = torch::empty({2 * N}, opts_i32_gpu);
    auto d_scalars   = torch::zeros({8}, opts_i32_gpu);

    cudaMemsetAsync(d_owner_px.data_ptr<int32_t>(), 0x7F, static_cast<size_t>(N) * sizeof(int32_t));
    cudaMemsetAsync(d_owner_ez.data_ptr<int32_t>(), 0x7F, static_cast<size_t>(N) * sizeof(int32_t));

    dim3 block2d(32, 8);
    dim3 grid2d(divUp(W, 32), divUp(H, 8));
    classify_boundary_kernel<<<grid2d, block2d>>>(src.data_ptr<uint8_t>(), d_nb_mask.data_ptr<uint8_t>(),
                                                  d_cand_keys.data_ptr<int32_t>(), d_scalars.data_ptr<int32_t>(), H, W);

    ws.ensure_pinned(16);
    cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    const int num_cands = ws.h_pinned_i32[SC_CAND_CNT];
    if (num_cands == 0)
    {
        return std::make_tuple(torch::empty({0, 2}, opts_i32_gpu), torch::zeros({1}, opts_i32_cpu),
                               torch::empty({0, 4}, opts_i32_cpu));
    }

    auto d_len_none   = torch::empty({num_cands}, opts_i32_gpu);
    auto d_len_simple = torch::empty({num_cands}, opts_i32_gpu);
    auto d_dlast      = torch::empty({num_cands}, opts_u8_gpu);
    auto d_alive      = torch::empty({num_cands}, opts_u8_gpu);

    const int block1d = 256;
    const int grid1d  = divUp(num_cands, block1d);
    trace_elect_fast_kernel<<<grid1d, block1d>>>(
        d_cand_keys.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(), d_len_none.data_ptr<int32_t>(),
        d_len_simple.data_ptr<int32_t>(), d_dlast.data_ptr<uint8_t>(), d_alive.data_ptr<uint8_t>(),
        d_scalars.data_ptr<int32_t>(), num_cands, W);

    cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    const int long_count = ws.h_pinned_i32[SC_LONG_CNT];

    // 若存在 > FAST_CAP(352) 步超长轮廓，启用 Pass 2b 纯长边紧凑图指针跳跃 (E_long << 8*B)
    int           E_long = 0;
    torch::Tensor d_px_to_bid, d_bid_to_px, d_pj_slab, d_edge_ez;
    int32_t      *p_e2s = nullptr, *p_pfx_cand = nullptr, *p_pfx_none = nullptr, *p_pfx_simp = nullptr;
    bool          has_long_winners = false;

    if (long_count > 0)
    {
        auto d_short_dir_u32 = torch::zeros({divUp(N, 4)}, opts_i32_gpu);
        mark_short_edges_kernel<<<grid1d, block1d>>>(
            d_cand_keys.data_ptr<int32_t>(), d_alive.data_ptr<uint8_t>(), d_nb_mask.data_ptr<uint8_t>(),
            reinterpret_cast<uint32_t *>(d_short_dir_u32.data_ptr<int32_t>()), num_cands, W);

        d_px_to_bid = torch::empty({N}, opts_i32_gpu);
        d_bid_to_px = torch::empty({N}, opts_i32_gpu);
        build_bid_kernel<<<divUp(N, block1d), block1d>>>(d_nb_mask.data_ptr<uint8_t>(), d_px_to_bid.data_ptr<int32_t>(),
                                                         d_bid_to_px.data_ptr<int32_t>(), d_scalars.data_ptr<int32_t>(),
                                                         N);
        cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        const int B          = ws.h_pinned_i32[SC_BID_CNT];
        const int num_states = B * 8;

        if (num_states > 0)
        {
            const int grid_s         = divUp(num_states, block1d);
            auto      d_state_to_eid = torch::empty({num_states}, opts_i32_gpu);
            count_long_edges_kernel<<<grid_s, block1d>>>(
                d_bid_to_px.data_ptr<int32_t>(), d_px_to_bid.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(),
                reinterpret_cast<const uint32_t *>(d_short_dir_u32.data_ptr<int32_t>()),
                d_state_to_eid.data_ptr<int32_t>(), d_scalars.data_ptr<int32_t>(), num_states, W);
            cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t),
                            cudaMemcpyDeviceToHost);
            cudaDeviceSynchronize();
            E_long = ws.h_pinned_i32[SC_EDGE_CNT];

            if (E_long > 0)
            {
                const int     grid_e = divUp(E_long, block1d);
                const int64_t el     = static_cast<int64_t>(E_long);
                d_pj_slab            = torch::empty({el * 12}, opts_i32_gpu);
                int32_t *slab        = d_pj_slab.data_ptr<int32_t>();
                p_e2s                = slab;
                int32_t *p_nxt_a     = slab + el * 1;
                int32_t *p_nxt_b     = slab + el * 2;
                int32_t *p_prev_o    = slab + el * 3;
                int32_t *p_mk_a      = slab + el * 4;
                int32_t *p_mk_b      = slab + el * 5;
                int32_t *p_pn_a      = slab + el * 6;
                int32_t *p_pn_b      = slab + el * 7;
                int32_t *p_ps_a      = slab + el * 8;
                int32_t *p_ps_b      = slab + el * 9;
                int32_t *p_pc_a      = slab + el * 10;
                int32_t *p_pc_b      = slab + el * 11;
                d_edge_ez            = torch::empty({E_long}, opts_u8_gpu);
                cudaMemsetAsync(p_prev_o, 0xFF, static_cast<size_t>(E_long) * sizeof(int32_t));

                fill_edge_to_state_kernel<<<grid_s, block1d>>>(d_state_to_eid.data_ptr<int32_t>(), p_e2s, num_states);
                init_long_edges_kernel<<<grid_e, block1d>>>(
                    p_e2s, d_state_to_eid.data_ptr<int32_t>(), d_bid_to_px.data_ptr<int32_t>(),
                    d_px_to_bid.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(), p_nxt_a, p_prev_o, p_mk_a, p_pn_a,
                    p_ps_a, p_pc_a, d_edge_ez.data_ptr<uint8_t>(), E_long, W);

                // Phase 1: 5^k (4-hop) 周期最小键跳跃，rounds = ceil(log_5(E_long))
                int    rounds_pj = 1;
                size_t cover     = 5;
                while (cover < static_cast<size_t>(E_long) && rounds_pj < 10)
                {
                    cover *= 5;
                    ++rounds_pj;
                }
                for (int r = 0; r < rounds_pj; ++r)
                {
                    int32_t *ni = (r & 1) ? p_nxt_b : p_nxt_a;
                    int32_t *no = (r & 1) ? p_nxt_a : p_nxt_b;
                    int32_t *mi = (r & 1) ? p_mk_b : p_mk_a;
                    int32_t *mo = (r & 1) ? p_mk_a : p_mk_b;
                    pj_cycle_min_kernel<<<grid_e, block1d>>>(ni, mi, no, mo, E_long);
                }
                int32_t *p_cycle_mk = (rounds_pj & 1) ? p_mk_b : p_mk_a;

                cudaMemcpyAsync(p_nxt_a, p_prev_o, static_cast<size_t>(E_long) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice);
                auto d_cand_s0 = torch::empty({num_cands}, opts_i32_gpu);
                cudaMemsetAsync(d_cand_s0.data_ptr<int32_t>(), 0xFF, static_cast<size_t>(num_cands) * sizeof(int32_t));
                cudaMemsetAsync(d_scalars.data_ptr<int32_t>() + SC_CHANGED, 0, sizeof(int32_t));
                elect_long_roots_kernel<<<grid1d, block1d>>>(
                    d_cand_keys.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(), d_px_to_bid.data_ptr<int32_t>(),
                    d_state_to_eid.data_ptr<int32_t>(), p_prev_o, p_cycle_mk, d_alive.data_ptr<uint8_t>(), p_nxt_a,
                    p_pc_a, d_cand_s0.data_ptr<int32_t>(), d_scalars.data_ptr<int32_t>(), num_cands, W);
                cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t),
                                cudaMemcpyDeviceToHost);
                cudaDeviceSynchronize();
                has_long_winners = (ws.h_pinned_i32[SC_CHANGED] > 0);

                if (has_long_winners)
                {
                    for (int lin_r = 0; lin_r < rounds_pj; ++lin_r)
                    {
                        int32_t *pi = (lin_r & 1) ? p_nxt_b : p_nxt_a;
                        int32_t *po = (lin_r & 1) ? p_nxt_a : p_nxt_b;
                        int32_t *ni = (lin_r & 1) ? p_pn_b : p_pn_a;
                        int32_t *no = (lin_r & 1) ? p_pn_a : p_pn_b;
                        int32_t *si = (lin_r & 1) ? p_ps_b : p_ps_a;
                        int32_t *so = (lin_r & 1) ? p_ps_a : p_ps_b;
                        int32_t *ci = (lin_r & 1) ? p_pc_b : p_pc_a;
                        int32_t *co = (lin_r & 1) ? p_pc_a : p_pc_b;
                        pj_prefix_sum_kernel<<<grid_e, block1d>>>(pi, ni, si, ci, po, no, so, co,
                                                                  d_scalars.data_ptr<int32_t>(), E_long);
                    }
                    p_pfx_none = (rounds_pj & 1) ? p_pn_b : p_pn_a;
                    p_pfx_simp = (rounds_pj & 1) ? p_ps_b : p_ps_a;
                    p_pfx_cand = (rounds_pj & 1) ? p_pc_b : p_pc_a;

                    finalize_long_cands_kernel<<<grid1d, block1d>>>(
                        d_cand_s0.data_ptr<int32_t>(), p_e2s, p_prev_o, p_pfx_none, p_pfx_simp,
                        d_alive.data_ptr<uint8_t>(), d_len_none.data_ptr<int32_t>(), d_len_simple.data_ptr<int32_t>(),
                        d_dlast.data_ptr<uint8_t>(), num_cands);
                }
            }
        }
    }

    // Kernel 3: owner_px / owner_ez 标记与固定点消歧 (<= FAST_CAP 短轮廓 vs > FAST_CAP 长轮廓 O(1) 并行)
    for (int round = 0; round < 8; ++round)
    {
        mark_owner_short_kernel<<<grid1d, block1d>>>(d_cand_keys.data_ptr<int32_t>(), d_alive.data_ptr<uint8_t>(),
                                                     d_len_none.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(),
                                                     d_owner_px.data_ptr<int32_t>(), d_owner_ez.data_ptr<int32_t>(),
                                                     num_cands, W);
        if (has_long_winners)
        {
            mark_owner_long_states_kernel<<<divUp(E_long, block1d), block1d>>>(
                p_pfx_cand, d_edge_ez.data_ptr<uint8_t>(), p_e2s, d_bid_to_px.data_ptr<int32_t>(),
                d_cand_keys.data_ptr<int32_t>(), d_alive.data_ptr<uint8_t>(), d_owner_px.data_ptr<int32_t>(),
                d_owner_ez.data_ptr<int32_t>(), E_long);
        }
        cudaMemsetAsync(d_scalars.data_ptr<int32_t>() + SC_CHANGED, 0, sizeof(int32_t));
        filter_leaders_kernel<<<grid1d, block1d>>>(d_cand_keys.data_ptr<int32_t>(), d_owner_px.data_ptr<int32_t>(),
                                                   d_owner_ez.data_ptr<int32_t>(), d_alive.data_ptr<uint8_t>(),
                                                   d_scalars.data_ptr<int32_t>(), num_cands);
        cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        if (ws.h_pinned_i32[SC_CHANGED] == 0)
            break;
        cudaMemsetAsync(d_owner_px.data_ptr<int32_t>(), 0x7F, static_cast<size_t>(N) * sizeof(int32_t));
        cudaMemsetAsync(d_owner_ez.data_ptr<int32_t>(), 0x7F, static_cast<size_t>(N) * sizeof(int32_t));
    }

    // 压缩存活轮廓
    auto d_surv_keys       = torch::empty({num_cands}, opts_i32_gpu);
    auto d_surv_cand_ids   = torch::empty({num_cands}, opts_i32_gpu);
    auto d_surv_len_none   = torch::empty({num_cands}, opts_i32_gpu);
    auto d_surv_len_simple = torch::empty({num_cands}, opts_i32_gpu);

    compact_survivors_kernel<<<grid1d, block1d>>>(
        d_cand_keys.data_ptr<int32_t>(), d_len_none.data_ptr<int32_t>(), d_len_simple.data_ptr<int32_t>(),
        d_alive.data_ptr<uint8_t>(), d_surv_keys.data_ptr<int32_t>(), d_surv_cand_ids.data_ptr<int32_t>(),
        d_surv_len_none.data_ptr<int32_t>(), d_surv_len_simple.data_ptr<int32_t>(), d_scalars.data_ptr<int32_t>(),
        num_cands);

    cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    const int num_surv = ws.h_pinned_i32[SC_SURV_CNT];
    if (num_surv == 0)
    {
        return std::make_tuple(torch::empty({0, 2}, opts_i32_gpu), torch::zeros({1}, opts_i32_cpu),
                               torch::empty({0, 4}, opts_i32_cpu));
    }

    auto [sorted_keys, sort_perm] = torch::sort(d_surv_keys.narrow(0, 0, num_surv));
    auto sorted_cand_ids          = d_surv_cand_ids.narrow(0, 0, num_surv).index_select(0, sort_perm);
    auto sorted_lens              = (method == CHAIN_NONE_VAL ? d_surv_len_none : d_surv_len_simple)
                           .narrow(0, 0, num_surv)
                           .index_select(0, sort_perm);

    // 优化 B1: RETR_LIST 完全留驻 GPU，无需向 CPU 回传 sorted_keys/cand_ids/lens！
    if (mode == RETR_LIST_VAL)
    {
        auto d_out_cand_ids = torch::flip(sorted_cand_ids, {0});
        auto d_out_lens     = torch::flip(sorted_lens, {0});
        auto d_out_offsets  = torch::empty({num_surv + 1}, opts_i32_gpu);
        d_out_offsets[0].zero_();
        auto d_out_off_tail = d_out_offsets.narrow(0, 1, num_surv);
        torch::cumsum_out(d_out_off_tail, d_out_lens, 0, torch::kInt32);

        cudaMemcpyAsync(ws.h_pinned_i32, d_out_offsets.data_ptr<int32_t>() + num_surv, sizeof(int32_t),
                        cudaMemcpyDeviceToHost);
        auto d_cand_to_oid = torch::full({num_cands}, -1, opts_i32_gpu);
        cudaDeviceSynchronize();
        const int total_pts = ws.h_pinned_i32[0];

        auto d_out_pts = torch::empty({total_pts, 2}, opts_i32_gpu);
        write_contour_short_exact_kernel<<<divUp(num_surv, block1d), block1d>>>(
            d_out_cand_ids.data_ptr<int32_t>(), d_cand_keys.data_ptr<int32_t>(), d_len_none.data_ptr<int32_t>(),
            d_dlast.data_ptr<uint8_t>(), d_out_offsets.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(),
            d_out_pts.data_ptr<int32_t>(), d_cand_to_oid.data_ptr<int32_t>(), num_surv, W, method);
        if (has_long_winners)
        {
            write_contour_long_states_kernel<<<divUp(E_long, block1d), block1d>>>(
                p_pfx_cand, p_pfx_none, p_pfx_simp, d_cand_to_oid.data_ptr<int32_t>(),
                d_out_offsets.data_ptr<int32_t>(), p_e2s, d_bid_to_px.data_ptr<int32_t>(),
                d_nb_mask.data_ptr<uint8_t>(), d_out_pts.data_ptr<int32_t>(), E_long, W, method);
        }

        auto h_offsets_ten = d_out_offsets.to(torch::kCPU);
        auto h_hier_ten    = torch::full({num_surv, 4}, -1, opts_i32_cpu);
        int32_t *hp        = h_hier_ten.data_ptr<int32_t>();
        for (int r = 0; r < num_surv; ++r)
        {
            hp[r * 4 + 0] = (r + 1 < num_surv) ? (r + 1) : -1;
            hp[r * 4 + 1] = (r > 0) ? (r - 1) : -1;
        }
        return std::make_tuple(d_out_pts, h_offsets_ten, h_hier_ten);
    }

    // 优化 C + B2: Warp 并行 int4 查找 direct_b + GPU 指针跳跃解析 parent
    auto d_direct_b = torch::empty({num_surv}, opts_i32_gpu);
    if (num_surv <= 4096)
    {
        // 每 8 个 warp 组成 1 个 256-线程 block
        find_direct_border_warp_kernel<<<divUp(num_surv, 8), 256>>>(
            sorted_keys.data_ptr<int32_t>(), d_owner_px.data_ptr<int32_t>(), d_owner_ez.data_ptr<int32_t>(),
            d_direct_b.data_ptr<int32_t>(), num_surv, W);
    }
    else
    {
        find_direct_border_thread_kernel<<<divUp(num_surv, block1d), block1d>>>(
            sorted_keys.data_ptr<int32_t>(), d_owner_px.data_ptr<int32_t>(), d_owner_ez.data_ptr<int32_t>(),
            d_direct_b.data_ptr<int32_t>(), num_surv, W);
    }

    auto d_parent = torch::empty({num_surv}, opts_i32_gpu);
    auto d_jump   = torch::empty({num_surv}, opts_i32_gpu);
    auto d_done   = torch::empty({num_surv}, opts_u8_gpu);
    const int grid_surv = divUp(num_surv, block1d);
    cudaMemsetAsync(d_scalars.data_ptr<int32_t>() + SC_CHANGED, 0, sizeof(int32_t));
    init_parent_resolve_kernel<<<grid_surv, block1d>>>(
        sorted_keys.data_ptr<int32_t>(), d_direct_b.data_ptr<int32_t>(), d_parent.data_ptr<int32_t>(),
        d_jump.data_ptr<int32_t>(), d_done.data_ptr<uint8_t>(), d_scalars.data_ptr<int32_t>(), num_surv);
    while (true)
    {
        cudaMemcpyAsync(ws.h_pinned_i32, d_scalars.data_ptr<int32_t>(), 8 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        if (ws.h_pinned_i32[SC_CHANGED] == 0)
            break;
        cudaMemsetAsync(d_scalars.data_ptr<int32_t>() + SC_CHANGED, 0, sizeof(int32_t));
        step_parent_resolve_kernel<<<grid_surv, block1d>>>(d_parent.data_ptr<int32_t>(), d_jump.data_ptr<int32_t>(),
                                                           d_done.data_ptr<uint8_t>(), d_scalars.data_ptr<int32_t>(),
                                                           num_surv);
    }

    // 打包 [sorted_keys, sorted_cand_ids, d_parent, sorted_lens] -> 单次 Pinned D2H！
    auto d_pack = torch::stack({sorted_keys, sorted_cand_ids, d_parent, sorted_lens}, 0).contiguous();
    const size_t total_pinned = static_cast<size_t>(num_surv) * 11 + 8;
    ws.ensure_pinned(total_pinned);
    int32_t *h_pack    = ws.h_pinned_i32;
    int32_t *h_out_buf = ws.h_pinned_i32 + static_cast<size_t>(num_surv) * 4;

    cudaMemcpyAsync(h_pack, d_pack.data_ptr<int32_t>(), static_cast<size_t>(num_surv) * 4 * sizeof(int32_t),
                    cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    const int32_t *kp = h_pack;
    const int32_t *cp = h_pack + num_surv;
    const int32_t *pp = h_pack + num_surv * 2;
    const int32_t *lp = h_pack + num_surv * 3;

    int32_t *out_cand_ptr = h_out_buf;
    int32_t *out_off_ptr  = h_out_buf + num_surv;
    int32_t *out_hier_ptr = h_out_buf + num_surv * 2 + 1;

    int num_out = 0, total_pts = 0;
    build_hierarchy_dfs_flat(ws, num_surv, mode, kp, cp, pp, lp, out_cand_ptr, out_off_ptr, out_hier_ptr, num_out,
                             total_pts);

    if (num_out == 0)
    {
        return std::make_tuple(torch::empty({0, 2}, opts_i32_gpu), torch::zeros({1}, opts_i32_cpu),
                               torch::empty({0, 4}, opts_i32_cpu));
    }

    // 单次 Pinned H2D 回传 [out_cand_ids, out_offsets]
    auto d_h2d_buf     = torch::empty({num_out * 2 + 1}, opts_i32_gpu);
    auto d_out_cand_ids = d_h2d_buf.narrow(0, 0, num_out);
    auto d_out_offsets  = d_h2d_buf.narrow(0, num_out, num_out + 1);
    cudaMemcpyAsync(d_out_cand_ids.data_ptr<int32_t>(), out_cand_ptr, static_cast<size_t>(num_out) * sizeof(int32_t),
                    cudaMemcpyHostToDevice);
    cudaMemcpyAsync(d_out_offsets.data_ptr<int32_t>(), out_off_ptr, static_cast<size_t>(num_out + 1) * sizeof(int32_t),
                    cudaMemcpyHostToDevice);

    auto d_out_pts     = torch::empty({total_pts, 2}, opts_i32_gpu);
    auto d_cand_to_oid = torch::full({num_cands}, -1, opts_i32_gpu);

    write_contour_short_exact_kernel<<<divUp(num_out, block1d), block1d>>>(
        d_out_cand_ids.data_ptr<int32_t>(), d_cand_keys.data_ptr<int32_t>(), d_len_none.data_ptr<int32_t>(),
        d_dlast.data_ptr<uint8_t>(), d_out_offsets.data_ptr<int32_t>(), d_nb_mask.data_ptr<uint8_t>(),
        d_out_pts.data_ptr<int32_t>(), d_cand_to_oid.data_ptr<int32_t>(), num_out, W, method);

    if (has_long_winners)
    {
        write_contour_long_states_kernel<<<divUp(E_long, block1d), block1d>>>(
            p_pfx_cand, p_pfx_none, p_pfx_simp, d_cand_to_oid.data_ptr<int32_t>(),
            d_out_offsets.data_ptr<int32_t>(), p_e2s, d_bid_to_px.data_ptr<int32_t>(),
            d_nb_mask.data_ptr<uint8_t>(), d_out_pts.data_ptr<int32_t>(), E_long, W, method);
    }

    auto h_offsets_ten = torch::empty({num_out + 1}, opts_i32_cpu);
    std::copy(out_off_ptr, out_off_ptr + num_out + 1, h_offsets_ten.data_ptr<int32_t>());
    auto h_hier_ten = torch::empty({num_out, 4}, opts_i32_cpu);
    std::copy(out_hier_ptr, out_hier_ptr + num_out * 4, h_hier_ten.data_ptr<int32_t>());

    return std::make_tuple(d_out_pts, h_offsets_ten, h_hier_ten);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(find_contours)
}
