// BF16 causal backward attention, d_qk = 128 or 192 with d_v = 128.
//
// Three launches, with no atomics, so the gradients are bitwise identical from run to run:
//   1. delta:  D = rowsum(dO * O) - dLSE, one fp32 value per query row.
//   2. dK, dV: each workgroup owns 128 keys of one KV head (32 per wave) and walks every query head of the KV head's
//              group and every query block at or after its keys, so dK and dV are summed in registers.
//   3. dQ:     each workgroup owns 128 queries of one head (32 per wave) and walks the key blocks up to the diagonal,
//              recomputing P from the forward's LSE.
// The scores are recomputed as P = exp2(s * scale * log2(e) - LSE * log2(e)) and dS = P * (dP - D).
//
// All MFMAs are 32x32x16 BF16. Tiles staged in LDS use the forward's V layout (4-row x 16-column subtiles), which
// serves both plain fragment reads (8 consecutive columns of one row) and the transposed ds_read_b64_tr_b16 fragments
// whose row order matches the element order of an MFMA accumulator, so a P or dS accumulator converted to BF16 is
// used directly as the other operand.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include "rt_bf16_d192.h"
#include "xcd_map.h"

namespace fmha_bwd {

using namespace hk;
using hk192::load16;
using hk192::v_frag_at;
using hk192::v_read_lane;

constexpr int NT = 256;  // 4 waves
constexpr int DV = 128;
constexpr float L2E = 1.4426950408889634f;
constexpr int TILE32 = 32 * 128;  // elements of a 32-row, 128-column LDS tile

// Element offset of (row, col) in a 128-column tile of 4x16 subtiles.
__device__ __forceinline__ int sub_off(int row, int col) {
    return (((row >> 2) * 8 + (col >> 4)) << 6) + ((row & 3) << 4) + (col & 15);
}

__device__ __forceinline__ uint32_t lds_addr(const void *p) { return (uint32_t)(uintptr_t)p; }

// Fragment of 8 consecutive columns of one row (an operand whose reduction runs along the columns).
__device__ __forceinline__ v8b frag(const bf16 *t, int row, int col) {
    return *reinterpret_cast<const __attribute__((address_space(3))) v8b *>(
        (uintptr_t)lds_addr(t + sub_off(row, col)));
}

// Transposed fragment: column 32 CB + lane % 32, the rows of 16-row strip SL in accumulator element order.
// a = tile address + v_read_lane(lane). The caller waits with lds_wait() before any use.
template <int SL, int CB>
__device__ __forceinline__ v8b tfrag(uint32_t a) {
    return v_frag_at<SL * 4096 + CB * 256>(a);
}

__device__ __forceinline__ void lds_wait() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Row of accumulator element i (column is lane % 32).
__device__ __forceinline__ int acc_row(int i, int g) { return ((i >> 2) << 3) + (g << 2) + (i & 3); }

template <bool Bshd>
__device__ __forceinline__ size_t head_off(int b, int h, int H, int M, int dim) {
    return Bshd ? ((size_t)b * M * H + h) * dim : ((size_t)b * H + h) * (size_t)M * dim;
}

// Stores a 32 x (32 * NB) accumulator block (rows r0 + acc_row, columns 32 cb + lane % 32), times mul, as BF16.
template <int NB>
__device__ __forceinline__ void store_acc(bf16 *base, int stride, int r0, const fx16 *acc, float mul) {
    const int lane = laneid(), l32 = lane & 31, g = lane >> 5;
#pragma unroll
    for (int cb = 0; cb < NB; ++cb)
#pragma unroll
        for (int i = 0; i < 16; ++i)
            base[(size_t)(r0 + acc_row(i, g)) * stride + 32 * cb + l32] = (bf16)(acc[cb][i] * mul);
}

// ---------------------------------------------------------------------------------------------------------------
// 1. D = rowsum(dO * O) - dLSE, in the LSE's (batch, head, seq) order. 16 lanes per row, 16 B per lane.
constexpr int DELTA_ROWS = NT / 16;
template <bool Bshd>
__global__ void __launch_bounds__(NT) delta_kernel(const bf16 *O, const bf16 *dO, const float *dlse, float *Dl, int M,
                                                   int Hq, int rows) {
    const int r = blockIdx.x * DELTA_ROWS + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;
    float s = 0.f;
    if (r < rows) {
        const int q = r % M, bh = r / M, h = bh % Hq, b = bh / Hq;
        const size_t off = (Bshd ? (((size_t)b * M + q) * Hq + h) * DV : (size_t)r * DV) + 8 * j;
        const v8b o = load16(O + off), d = load16(dO + off);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            s += (float)o[e] * (float)d[e];
    }
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1)
        s += __shfl_xor(s, m, 16);
    if (r < rows && j == 0)
        Dl[r] = dlse ? s - dlse[r] : s;
}

// ---------------------------------------------------------------------------------------------------------------
// 2. dK and dV. Grid (N / 128, Hkv, B).
template <int D>
struct DkdvSmem {
    static constexpr int NQT = D / 128 + (D % 128 ? 1 : 0);  // Q tiles of 128 columns
    static constexpr int ELEMS = (NQT + 1) * TILE32;         // Q tiles, then the dO tile
    static constexpr int BUF = ELEMS * 2 + 64 * 4;           // + LSE * log2(e) [32], D [32]
    static constexpr int BYTES = 2 * BUF;
};

template <int D, bool Bshd>
__global__ void __launch_bounds__(NT, 1) dkdv_kernel(const bf16 *Q, const bf16 *K, const bf16 *V, const bf16 *dO,
                                                     const float *Lse, const float *Dl, bf16 *dK, bf16 *dV, int M,
                                                     int Hq, int Hkv, float c, float scale) {
    using S = DkdvSmem<D>;
    constexpr int DS = D / 16, DB = D / 32;
    constexpr int QC = 32 * D / 8 / NT, OC = 32 * DV / 8 / NT;
    extern __shared__ __attribute__((aligned(16))) unsigned char smem[];

    const int tid = threadIdx.x, lane = tid & 63, l32 = lane & 31, g = lane >> 5;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int kvb = blockIdx.x, hk = blockIdx.y, b = blockIdx.z;
    const int G = Hq / Hkv;
    const int qs = Bshd ? Hq * D : D, ks = Bshd ? Hkv * D : D, vs = Bshd ? Hkv * DV : DV, os = Bshd ? Hq * DV : DV;
    const int k0 = kvb * 128 + wave * 32;

    // K and V of this wave's 32 keys, as the B operands of S = Q K^T and dP = dO V^T.
    v8b kf[DS], vf[DV / 16];
    {
        const bf16 *kr = K + head_off<Bshd>(b, hk, Hkv, M, D) + (size_t)(k0 + l32) * ks + 8 * g;
        const bf16 *vr = V + head_off<Bshd>(b, hk, Hkv, M, DV) + (size_t)(k0 + l32) * vs + 8 * g;
#pragma unroll
        for (int s = 0; s < DS; ++s)
            kf[s] = load16(kr + 16 * s);
#pragma unroll
        for (int s = 0; s < DV / 16; ++s)
            vf[s] = load16(vr + 16 * s);
    }
    fx16 dk[DB], dv[DV / 32];
#pragma unroll
    for (int i = 0; i < DB; ++i)
        dk[i] = fx16_zero();
#pragma unroll
    for (int i = 0; i < DV / 32; ++i)
        dv[i] = fx16_zero();

    const int qb0 = kvb * 4;              // first query block that sees these keys
    const int per_head = M / 32 - qb0;
    const int total = G * per_head;

    auto qtile = [&](int buf, int t) { return reinterpret_cast<bf16 *>(smem + buf * S::BUF) + t * TILE32; };
    auto dotile = [&](int buf) { return reinterpret_cast<bf16 *>(smem + buf * S::BUF) + S::NQT * TILE32; };
    auto stats = [&](int buf) { return reinterpret_cast<float *>(smem + buf * S::BUF + S::ELEMS * 2); };

    v8b rq[QC], ro[OC];
    float rl = 0.f;
    auto gload = [&](int it) {
        const int h = hk * G + it / per_head, qb = qb0 + it % per_head;
        const bf16 *Qh = Q + head_off<Bshd>(b, h, Hq, M, D) + (size_t)qb * 32 * qs;
        const bf16 *Oh = dO + head_off<Bshd>(b, h, Hq, M, DV) + (size_t)qb * 32 * os;
#pragma unroll
        for (int k = 0; k < QC; ++k) {
            const int cc = tid + k * NT, row = cc / (D / 8), col = (cc % (D / 8)) * 8;
            rq[k] = load16(Qh + (size_t)row * qs + col);
        }
#pragma unroll
        for (int k = 0; k < OC; ++k) {
            const int cc = tid + k * NT, row = cc / (DV / 8), col = (cc % (DV / 8)) * 8;
            ro[k] = load16(Oh + (size_t)row * os + col);
        }
        if (tid < 64) {
            const size_t r = ((size_t)b * Hq + h) * M + qb * 32 + (tid & 31);
            rl = tid < 32 ? Lse[r] * L2E : Dl[r];
        }
    };
    auto swrite = [&](int buf) {
#pragma unroll
        for (int k = 0; k < QC; ++k) {
            const int cc = tid + k * NT, row = cc / (D / 8), col = (cc % (D / 8)) * 8;
            *reinterpret_cast<v8b *>(qtile(buf, col >> 7) + sub_off(row, col & 127)) = rq[k];
        }
#pragma unroll
        for (int k = 0; k < OC; ++k) {
            const int cc = tid + k * NT, row = cc / (DV / 8), col = (cc % (DV / 8)) * 8;
            *reinterpret_cast<v8b *>(dotile(buf) + sub_off(row, col)) = ro[k];
        }
        if (tid < 64)
            stats(buf)[tid] = rl;
    };

    if (total > 0) {
        gload(0);
        swrite(0);
    }
    __syncthreads();
    const uint32_t tl = v_read_lane(lane);
#pragma unroll 1
    for (int it = 0; it < total; ++it) {
        const int buf = it & 1;
        if (it + 1 < total)
            gload(it + 1);
        const int q0 = (qb0 + it % per_head) * 32;
        if (q0 + 31 >= k0) {  // wave-uniform: otherwise every key of this wave is after every query
            const bf16 *qt0 = qtile(buf, 0), *qt1 = qtile(buf, S::NQT - 1), *dot = dotile(buf);
            const float *st = stats(buf);
            fx16 s = fx16_zero(), dp = fx16_zero();
#pragma unroll
            for (int k = 0; k < DS; ++k)
                s = mfma16(frag(k < 8 ? qt0 : qt1, l32, (16 * k & 127) + 8 * g), kf[k], s);
#pragma unroll
            for (int k = 0; k < DV / 16; ++k)
                dp = mfma16(frag(dot, l32, 16 * k + 8 * g), vf[k], dp);
            // S, dP: rows are queries q0 + acc_row, columns keys k0 + lane % 32.
            const bool diag = q0 < k0 + 31;
            fx16 p, ds;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int row = acc_row(i, g);
                float pi = exp2_hw(__builtin_fmaf(s[i], c, -st[row]));
                if (diag && k0 + l32 > q0 + row)
                    pi = 0.f;
                p[i] = pi;
                ds[i] = pi * (dp[i] - st[32 + row]);
            }
            const v8b pa0 = cvt8(p, 0), pa1 = cvt8(p, 8), sa0 = cvt8(ds, 0), sa1 = cvt8(ds, 8);
            // dV += P^T dO
            {
                const uint32_t a = lds_addr(dot) + tl;
                const v8b t00 = tfrag<0, 0>(a), t01 = tfrag<0, 1>(a), t02 = tfrag<0, 2>(a), t03 = tfrag<0, 3>(a);
                const v8b t10 = tfrag<1, 0>(a), t11 = tfrag<1, 1>(a), t12 = tfrag<1, 2>(a), t13 = tfrag<1, 3>(a);
                lds_wait();
                dv[0] = mfma16(pa1, t10, mfma16(pa0, t00, dv[0]));
                dv[1] = mfma16(pa1, t11, mfma16(pa0, t01, dv[1]));
                dv[2] = mfma16(pa1, t12, mfma16(pa0, t02, dv[2]));
                dv[3] = mfma16(pa1, t13, mfma16(pa0, t03, dv[3]));
            }
            // dK += dS^T Q (scaled at the end)
            {
                const uint32_t a = lds_addr(qt0) + tl;
                const v8b t00 = tfrag<0, 0>(a), t01 = tfrag<0, 1>(a), t02 = tfrag<0, 2>(a), t03 = tfrag<0, 3>(a);
                const v8b t10 = tfrag<1, 0>(a), t11 = tfrag<1, 1>(a), t12 = tfrag<1, 2>(a), t13 = tfrag<1, 3>(a);
                lds_wait();
                dk[0] = mfma16(sa1, t10, mfma16(sa0, t00, dk[0]));
                dk[1] = mfma16(sa1, t11, mfma16(sa0, t01, dk[1]));
                dk[2] = mfma16(sa1, t12, mfma16(sa0, t02, dk[2]));
                dk[3] = mfma16(sa1, t13, mfma16(sa0, t03, dk[3]));
            }
            if constexpr (DB > 4) {
                const uint32_t a = lds_addr(qt1) + tl;
                const v8b t00 = tfrag<0, 0>(a), t01 = tfrag<0, 1>(a);
                const v8b t10 = tfrag<1, 0>(a), t11 = tfrag<1, 1>(a);
                lds_wait();
                dk[4] = mfma16(sa1, t10, mfma16(sa0, t00, dk[4]));
                dk[5] = mfma16(sa1, t11, mfma16(sa0, t01, dk[5]));
            }
        }
        if (it + 1 < total)
            swrite(buf ^ 1);
        __syncthreads();
    }

    store_acc<DB>(dK + head_off<Bshd>(b, hk, Hkv, M, D), ks, k0, dk, scale);
    store_acc<DV / 32>(dV + head_off<Bshd>(b, hk, Hkv, M, DV), vs, k0, dv, 1.f);
}

// ---------------------------------------------------------------------------------------------------------------
// 3. dQ. Grid (M / 128, Hq, B), the longest query blocks first.
template <int D>
struct DqSmem {
    static constexpr int NKT = D / 128 + (D % 128 ? 1 : 0);   // K tiles of 128 columns
    static constexpr int BUF = (NKT + 1) * 2 * TILE32 * 2;    // 64-row K tiles, then the 64-row V tile
    static constexpr int BYTES = 2 * BUF;
};

template <int D, bool Bshd>
__global__ void __launch_bounds__(NT, 1) dq_kernel(const bf16 *Q, const bf16 *K, const bf16 *V, const bf16 *dO,
                                                   const float *Lse, const float *Dl, bf16 *dQ, int M, int Hq,
                                                   int Hkv, float c, float scale) {
    using S = DqSmem<D>;
    constexpr int DS = D / 16, DB = D / 32;
    constexpr int KC = 64 * D / 8 / NT, VC = 64 * DV / 8 / NT;
    constexpr int T64 = 2 * TILE32;
    extern __shared__ __attribute__((aligned(16))) unsigned char smem[];

    const int tid = threadIdx.x, lane = tid & 63, l32 = lane & 31, g = lane >> 5;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int blk = gridDim.x - 1 - blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int hk = h / (Hq / Hkv);
    const int qs = Bshd ? Hq * D : D, ks = Bshd ? Hkv * D : D, vs = Bshd ? Hkv * DV : DV, os = Bshd ? Hq * DV : DV;
    const int q0 = blk * 128 + wave * 32;

    // Q and dO of this wave's 32 queries, as the B operands of S^T = K Q^T and dP^T = V dO^T.
    v8b qf[DS], of[DV / 16];
    {
        const bf16 *qr = Q + head_off<Bshd>(b, h, Hq, M, D) + (size_t)(q0 + l32) * qs + 8 * g;
        const bf16 *orow = dO + head_off<Bshd>(b, h, Hq, M, DV) + (size_t)(q0 + l32) * os + 8 * g;
#pragma unroll
        for (int s = 0; s < DS; ++s)
            qf[s] = load16(qr + 16 * s);
#pragma unroll
        for (int s = 0; s < DV / 16; ++s)
            of[s] = load16(orow + 16 * s);
    }
    const size_t lr = ((size_t)b * Hq + h) * M + q0 + l32;
    const float lse2 = Lse[lr] * L2E, dd = Dl[lr];
    fx16 dq[DB];
#pragma unroll
    for (int i = 0; i < DB; ++i)
        dq[i] = fx16_zero();

    const bf16 *Kh = K + head_off<Bshd>(b, hk, Hkv, M, D);
    const bf16 *Vh = V + head_off<Bshd>(b, hk, Hkv, M, DV);
    const int total = 2 * blk + 2;  // 64-key tiles up to the block's last query

    auto ktile = [&](int buf, int t) { return reinterpret_cast<bf16 *>(smem + buf * S::BUF) + t * T64; };
    auto vtile = [&](int buf) { return reinterpret_cast<bf16 *>(smem + buf * S::BUF) + S::NKT * T64; };

    v8b rk[KC], rv[VC];
    auto gload = [&](int t) {
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int cc = tid + k * NT, row = cc / (D / 8), col = (cc % (D / 8)) * 8;
            rk[k] = load16(Kh + (size_t)(t * 64 + row) * ks + col);
        }
#pragma unroll
        for (int k = 0; k < VC; ++k) {
            const int cc = tid + k * NT, row = cc / (DV / 8), col = (cc % (DV / 8)) * 8;
            rv[k] = load16(Vh + (size_t)(t * 64 + row) * vs + col);
        }
    };
    auto swrite = [&](int buf) {
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int cc = tid + k * NT, row = cc / (D / 8), col = (cc % (D / 8)) * 8;
            *reinterpret_cast<v8b *>(ktile(buf, col >> 7) + sub_off(row, col & 127)) = rk[k];
        }
#pragma unroll
        for (int k = 0; k < VC; ++k) {
            const int cc = tid + k * NT, row = cc / (DV / 8), col = (cc % (DV / 8)) * 8;
            *reinterpret_cast<v8b *>(vtile(buf) + sub_off(row, col)) = rv[k];
        }
    };

    gload(0);
    swrite(0);
    __syncthreads();
    const uint32_t tl = v_read_lane(lane);
#pragma unroll 1
    for (int t = 0; t < total; ++t) {
        const int buf = t & 1;
        if (t + 1 < total)
            gload(t + 1);
        if (t * 64 <= q0 + 31) {  // wave-uniform
            const bf16 *kt0 = ktile(buf, 0), *kt1 = ktile(buf, S::NKT - 1), *vt = vtile(buf);
            const bool diag = t * 64 + 63 > q0;
            v8b dsb[4];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                // S^T, dP^T: rows are keys t * 64 + 32 hh + acc_row, columns queries q0 + lane % 32.
                fx16 s = fx16_zero(), dp = fx16_zero();
#pragma unroll
                for (int k = 0; k < DS; ++k)
                    s = mfma16(frag(k < 8 ? kt0 : kt1, 32 * hh + l32, (16 * k & 127) + 8 * g), qf[k], s);
#pragma unroll
                for (int k = 0; k < DV / 16; ++k)
                    dp = mfma16(frag(vt, 32 * hh + l32, 16 * k + 8 * g), of[k], dp);
                fx16 ds;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float pi = exp2_hw(__builtin_fmaf(s[i], c, -lse2));
                    if (diag && t * 64 + 32 * hh + acc_row(i, g) > q0 + l32)
                        pi = 0.f;
                    ds[i] = pi * (dp[i] - dd);
                }
                dsb[2 * hh] = cvt8(ds, 0);
                dsb[2 * hh + 1] = cvt8(ds, 8);
            }
            // dQ += dS K (scaled at the end)
            {
                const uint32_t a = lds_addr(kt0) + tl;
#pragma unroll
                for (int cb = 0; cb < 4; ++cb) {
                    v8b f0, f1, f2, f3;
                    switch (cb) {
#define ZYFA_TF(CB)                  \
    case CB:                         \
        f0 = tfrag<0, CB>(a);        \
        f1 = tfrag<1, CB>(a);        \
        f2 = tfrag<2, CB>(a);        \
        f3 = tfrag<3, CB>(a);        \
        break;
                        ZYFA_TF(0)
                        ZYFA_TF(1)
                        ZYFA_TF(2)
                        ZYFA_TF(3)
                    }
                    lds_wait();
                    dq[cb] = mfma16(dsb[3], f3, mfma16(dsb[2], f2, mfma16(dsb[1], f1, mfma16(dsb[0], f0, dq[cb]))));
                }
            }
            if constexpr (DB > 4) {
                const uint32_t a = lds_addr(kt1) + tl;
#pragma unroll
                for (int cb = 0; cb < 2; ++cb) {
                    v8b f0, f1, f2, f3;
                    switch (cb) {
                        ZYFA_TF(0)
                        ZYFA_TF(1)
                    }
                    lds_wait();
                    dq[4 + cb] =
                        mfma16(dsb[3], f3, mfma16(dsb[2], f2, mfma16(dsb[1], f1, mfma16(dsb[0], f0, dq[4 + cb]))));
                }
            }
#undef ZYFA_TF
        }
        if (t + 1 < total)
            swrite(buf ^ 1);
        __syncthreads();
    }

    store_acc<DB>(dQ + head_off<Bshd>(b, h, Hq, M, D), qs, q0, dq, scale);
}

// ---------------------------------------------------------------------------------------------------------------
template <int D, bool Bshd>
static void launch(const bf16 *q, const bf16 *k, const bf16 *v, const bf16 *o, const bf16 *dout, const float *lse,
                   const float *dlse, float *Dl, bf16 *dq, bf16 *dk, bf16 *dv, int B, int M, int Hq, int Hkv,
                   float scale, hipStream_t stream) {
    const float c = scale * L2E;
    const int rows = B * Hq * M;
    delta_kernel<Bshd><<<(rows + DELTA_ROWS - 1) / DELTA_ROWS, NT, 0, stream>>>(o, dout, dlse, Dl, M, Hq, rows);
    hip_check(hipGetLastError(), "zyfa bwd delta launch");

    const int s1 = DkdvSmem<D>::BYTES, s2 = DqSmem<D>::BYTES;
    hip_check(hipFuncSetAttribute((const void *)dkdv_kernel<D, Bshd>, hipFuncAttributeMaxDynamicSharedMemorySize, s1),
              "hipFuncSetAttribute");
    hip_check(hipFuncSetAttribute((const void *)dq_kernel<D, Bshd>, hipFuncAttributeMaxDynamicSharedMemorySize, s2),
              "hipFuncSetAttribute");
    dkdv_kernel<D, Bshd><<<dim3(M / 128, Hkv, B), NT, s1, stream>>>(q, k, v, dout, lse, Dl, dk, dv, M, Hq, Hkv, c,
                                                                     scale);
    hip_check(hipGetLastError(), "zyfa bwd dkdv launch");
    dq_kernel<D, Bshd><<<dim3(M / 128, Hq, B), NT, s2, stream>>>(q, k, v, dout, lse, Dl, dq, M, Hq, Hkv, c, scale);
    hip_check(hipGetLastError(), "zyfa bwd dq launch");
}

// Returns {dq, dk, dv}. lse is the forward's (batch * heads, seq) or (batch, heads, seq) float32 log-sum-exp, and
// dlse, if given, the gradient of that output.
std::vector<torch::Tensor> backward(torch::Tensor dout, torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                    torch::Tensor out, torch::Tensor lse, c10::optional<torch::Tensor> dlse,
                                    double scale, bool bshd) {
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device() && out.device() == q.device() &&
                    dout.device() == q.device() && lse.device() == q.device(),
                "zyfa bwd: all tensors must be on the same GPU");
    const c10::cuda::OptionalCUDAGuard device_guard(q.device());
    for (const auto &t : {dout, q, k, v, out})
        TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.dim() == 4, "zyfa bwd needs 4-D bfloat16 tensors");
    TORCH_CHECK(lse.scalar_type() == at::kFloat, "zyfa bwd needs a float32 LSE");
    TORCH_CHECK(fmha_scale_finite(scale) && scale >= 0, "zyfa bwd needs a finite scale >= 0");
    dout = dout.contiguous();
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    out = out.contiguous();
    lse = lse.contiguous();
    const int B = q.size(0), D = q.size(3), Dv = v.size(3);
    const int Hq = bshd ? q.size(2) : q.size(1), M = bshd ? q.size(1) : q.size(2);
    const int Hkv = bshd ? k.size(2) : k.size(1), N = bshd ? k.size(1) : k.size(2);
    TORCH_CHECK((D == 128 || D == 192) && Dv == 128 && k.size(3) == D, "zyfa bwd takes (d_qk, d_v) = (128, 128) or "
                                                                       "(192, 128)");
    TORCH_CHECK(M == N && M % 128 == 0, "zyfa bwd needs seqlen_q == seqlen_k, a multiple of 128");
    TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "zyfa bwd: nheads must be a multiple of nheads_k");
    TORCH_CHECK(lse.numel() == (int64_t)B * Hq * M, "zyfa bwd: LSE has the wrong size");
    TORCH_CHECK(out.sizes() == (bshd ? at::IntArrayRef{B, M, Hq, Dv} : at::IntArrayRef{B, Hq, M, Dv}) &&
                    dout.sizes() == out.sizes(),
                "zyfa bwd: out and dout must have the shape of the forward output");
    torch::Tensor dl;
    const float *dlp = nullptr;
    if (dlse.has_value() && dlse->defined()) {
        dl = dlse->to(at::kFloat).contiguous();
        TORCH_CHECK(dl.numel() == lse.numel(), "zyfa bwd: dlse has the wrong size");
        dlp = dl.data_ptr<float>();
    }
    auto dq = torch::empty_like(q), dk = torch::empty_like(k), dv = torch::empty_like(v);
    if (B == 0 || Hq == 0 || M == 0)
        return {dq.zero_(), dk.zero_(), dv.zero_()};
    auto Dl = torch::empty({(int64_t)B * Hq * M}, q.options().dtype(at::kFloat));
    auto P = [](const torch::Tensor &t) { return reinterpret_cast<const bf16 *>(t.data_ptr()); };
    auto W = [](torch::Tensor &t) { return reinterpret_cast<bf16 *>(t.data_ptr()); };
    const hipStream_t st = at::cuda::getCurrentCUDAStream();
#define ZYFA_BWD(DD, BS)                                                                                           \
    launch<DD, BS>(P(q), P(k), P(v), P(out), P(dout), lse.data_ptr<float>(), dlp, Dl.data_ptr<float>(), W(dq),    \
                   W(dk), W(dv), B, M, Hq, Hkv, (float)scale, st)
    if (D == 128)
        bshd ? ZYFA_BWD(128, true) : ZYFA_BWD(128, false);
    else
        bshd ? ZYFA_BWD(192, true) : ZYFA_BWD(192, false);
#undef ZYFA_BWD
    return {dq, dk, dv};
}

} // namespace fmha_bwd
