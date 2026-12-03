#pragma once
// FP8 (e4m3) tiles and helpers for d_qk = d_v = 256 with 128-key tiles (32x32x64 MFMA). Four 64-wide Q
// chunks and eight 32-wide O fragments. K and V are read from LDS by inline-asm DS reads.
#include "rt.h"

namespace hk8_256 {

using namespace hk;
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int v2i32 __attribute__((ext_vector_type(2)));

constexpr int KN = 128, D = 256, Dv = 256, NKB = 4;

__device__ __forceinline__ fx16 kh_mma(i32x8 a, i32x8 b, fx16 c) {
    fx16 o = c;
    asm volatile("v_mfma_f32_32x32x64_f8f6f4 %0, %1, %2, %0" : "+v"(o) : "v"(a), "v"(b));
    return o;
}

// Accumulator is the literal 0 (first MFMA of a chain).
__device__ __forceinline__ fx16 kh_mma0(i32x8 a, i32x8 b) {
    fx16 o;
    asm volatile("v_mfma_f32_32x32x64_f8f6f4 %0, %1, %2, 0" : "=v"(o) : "v"(a), "v"(b));
    return o;
}

// PV with a per-lane E8M0 scale on P (B): the lane's 32-key block times 2^(sb - 127).
__device__ __forceinline__ fx16 kh_mma_sb(i32x8 a, i32x8 b, fx16 c, int sb) {
    fx16 o = c;
    asm volatile("v_mfma_scale_f32_32x32x64_f8f6f4 %0, %1, %2, %0, %3, %4 op_sel_hi:[0,0,0]"
                 : "+v"(o) : "v"(a), "v"(b), "v"(127), "v"(sb));
    return o;
}

// The compiler pads no wait states after inline-asm MFMAs: wait out the 16-pass result latency before a VALU read.
__device__ __forceinline__ void mfma_rd_fence(fx16 &a, fx16 &b) {
    asm volatile("s_nop 15\n\ts_nop 3" : "+v"(a), "+v"(b));
}

struct alignas(16) st8 {
    unsigned char data[KN * D];
};

struct q8_tile {
    i32x8 d0, d1, d2, d3;
};

// O^T 256x32 = 8 fx16.
struct o8_tile {
    fx16 a, b, c, d, e, f, g, h;
};

// S^T of 128 keys = four 32-key C tiles.
struct s4_tile {
    fx16 a, b, c, d;
};

// One QK pair of K fragments (4 x b128); reused for the next tile's first pair.
struct k_frag {
    i32x4 a0, a1, b0, b1;
};

__device__ __forceinline__ void pin_q8(q8_tile &q) {
    asm volatile("" : "+v"(q.d0), "+v"(q.d1), "+v"(q.d2), "+v"(q.d3));
}

__device__ __forceinline__ void zero_o8(o8_tile &o) {
    o.a = fx16_zero();
    o.b = fx16_zero();
    o.c = fx16_zero();
    o.d = fx16_zero();
    o.e = fx16_zero();
    o.f = fx16_zero();
    o.g = fx16_zero();
    o.h = fx16_zero();
}

__device__ __forceinline__ void mfma_rd_fence(o8_tile &o) {
    asm volatile("s_nop 15\n\ts_nop 3" : "+v"(o.a), "+v"(o.b), "+v"(o.c), "+v"(o.d), "+v"(o.e), "+v"(o.f),
                 "+v"(o.g), "+v"(o.h));
}
__device__ __forceinline__ void pin_kf(k_frag &f) {
    asm volatile("" : "+v"(f.a0), "+v"(f.a1), "+v"(f.b0), "+v"(f.b1));
}
// The last tile's PV issues K reads into kf that nothing waits on: drain them before the epilogue.
__device__ __forceinline__ void drain_kf(k_frag &f) {
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(f.a0), "+v"(f.a1), "+v"(f.b0), "+v"(f.b1));
}
__device__ __forceinline__ void mfma_rd_fence(o_tile &o) {
    asm volatile("s_nop 15\n\ts_nop 3" : "+v"(o.a), "+v"(o.b), "+v"(o.c), "+v"(o.d));
}

__device__ __forceinline__ i32x8 load32(const unsigned char *p) {
    i32x8 x;
    __builtin_memcpy(&x, p, 32);
    return x;
}

// Two b128 halves as one 8-VGPR MFMA operand.
__device__ __forceinline__ i32x8 pack8(i32x4 lo, i32x4 hi) {
    return (i32x8){lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

// LDS address of p in a VGPR. The DS reads below are inline asm, so their lgkmcnt waits are placed by hand.
__device__ __forceinline__ uint32_t lds_u32(const unsigned char *p) {
    uint32_t off;
    asm volatile("v_mov_b32 %0, %1"
                 : "=v"(off)
                 : "v"((const __attribute__((address_space(3))) unsigned char *)p));
    return off;
}

template <int Off>
__device__ __forceinline__ void ds_b128(i32x4 &dst, uint32_t addr) {
    if constexpr (Off == 0)
        asm volatile("ds_read_b128 %0, %1" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 16)
        asm volatile("ds_read_b128 %0, %1 offset:16" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 4096)
        asm volatile("ds_read_b128 %0, %1 offset:4096" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 4112)
        asm volatile("ds_read_b128 %0, %1 offset:4112" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 8192)
        asm volatile("ds_read_b128 %0, %1 offset:8192" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 8208)
        asm volatile("ds_read_b128 %0, %1 offset:8208" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 12288)
        asm volatile("ds_read_b128 %0, %1 offset:12288" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 12304)
        asm volatile("ds_read_b128 %0, %1 offset:12304" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 16384)
        asm volatile("ds_read_b128 %0, %1 offset:16384" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 16400)
        asm volatile("ds_read_b128 %0, %1 offset:16400" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 24576)
        asm volatile("ds_read_b128 %0, %1 offset:24576" : "=&v"(dst) : "v"(addr));
    else if constexpr (Off == 24592)
        asm volatile("ds_read_b128 %0, %1 offset:24592" : "=&v"(dst) : "v"(addr));
    else
        static_assert(Off == 0, "ds_b128 offset");
}

__device__ __forceinline__ v2i32 ds_tr8(uint32_t addr) {
    v2i32 r;
    asm volatile("ds_read_b64_tr_b8 %0, %1" : "=&v"(r) : "v"(addr));
    return r;
}

// Immediate offset in the instruction: a computed address would cost a v_add per read.
template <int OFF>
__device__ __forceinline__ v2i32 ds_tr8o(uint32_t addr) {
    v2i32 r;
    asm volatile("ds_read_b64_tr_b8 %0, %1 offset:%2" : "=&v"(r) : "v"(addr), "i"(OFF));
    return r;
}

// Half of a K tile (512 x 16 B). LDS 32-byte chunk P of a key holds global chunk P ^ (key / 4) (bank swizzle).
template <int Pass>
__device__ __forceinline__ void prefetch_k_pass(st8 &sm, const unsigned char *g, int seq_stride = D) {
    const int c = (int)threadIdx.x + Pass * 512;
    const int key = c / (D / 16);
    const int off16 = (c % (D / 16)) * 16;
    const int P = off16 / 32, r = off16 % 32;
    const int L = (P ^ (key >> 2)) & 7;
    const uint32_t range = (uint32_t)KN * (uint32_t)seq_stride;
    const uint32_t voff = (uint32_t)key * (uint32_t)seq_stride + (uint32_t)L * 32u + (uint32_t)r;
    g2s16(g, sm.data + key * D + P * 32 + r, voff, range);
}

// Half of a V tile, laid out for ds_read_b64_tr_b8.
template <int Pass>
__device__ __forceinline__ void prefetch_v_pass(st8 &sm, const unsigned char *g, int seq_stride = Dv) {
    constexpr int NK_BITS = 2;
    const int c = (int)threadIdx.x + Pass * 512;
    const int pp = c * 16, tile = pp / 128, t = (pp % 128) / 16, dg = tile % (Dv / 16),
              rest = tile / (Dv / 16);
    const int half = rest & 1, nk = (rest >> 1) & (NKB - 1), gt = (rest >> (1 + NK_BITS)) & 1;
    const int key = nk * 32 + gt * 4 + half * 16 + (t / 4) * 8 + (t % 4);
    const uint32_t range = (uint32_t)KN * (uint32_t)seq_stride;
    const uint32_t voff = (uint32_t)key * (uint32_t)seq_stride + (uint32_t)dg * 16u;
    g2s16(g, sm.data + c * 16, voff, range);
}

__device__ __forceinline__ void prefetch_k(st8 &sm, const unsigned char *g, int seq_stride = D) {
    prefetch_k_pass<0>(sm, g, seq_stride);
    prefetch_k_pass<1>(sm, g, seq_stride);
    prefetch_k_pass<2>(sm, g, seq_stride);
    prefetch_k_pass<3>(sm, g, seq_stride);
}

__device__ __forceinline__ void prefetch_v(st8 &sm, const unsigned char *g, int seq_stride = Dv) {
    prefetch_v_pass<0>(sm, g, seq_stride);
    prefetch_v_pass<1>(sm, g, seq_stride);
    prefetch_v_pass<2>(sm, g, seq_stride);
    prefetch_v_pass<3>(sm, g, seq_stride);
}

__device__ __forceinline__ void load_q8(q8_tile &dst, const unsigned char *g, int seq_stride = D) {
    const int c32 = laneid() & 31, gb = laneid() >> 5;
    dst.d0 = load32(g + (size_t)c32 * seq_stride + 0 * 64 + gb * 32);
    dst.d1 = load32(g + (size_t)c32 * seq_stride + 1 * 64 + gb * 32);
    dst.d2 = load32(g + (size_t)c32 * seq_stride + 2 * 64 + gb * 32);
    dst.d3 = load32(g + (size_t)c32 * seq_stride + 3 * 64 + gb * 32);
}

__device__ __forceinline__ i32x8 pack_v2x4(v2i32 r0, v2i32 r1, v2i32 r2, v2i32 r3) {
    return (i32x8){r0[0], r0[1], r1[0], r1[1], r2[0], r2[1], r3[0], r3[1]};
}

__device__ __forceinline__ uint32_t v_tr8_off(uint32_t vbase, int j, int nk, int half) {
    const int c32 = laneid() & 31, gb = laneid() >> 5;
    const int dg = j * 2 + (c32 >> 4);
    const int tile = ((gb * NKB + nk) * 2 + half) * (Dv / 16) + dg;
    return vbase + (uint32_t)(tile * 128 + (c32 & 15) * 8);
}

__device__ __forceinline__ uint32_t k_off(uint32_t kbase, int ds) {
    const int c32 = laneid() & 31, gb = laneid() >> 5;
    const int P = ((ds * 2 + gb) ^ (c32 >> 2)) & 7;
    return kbase + (uint32_t)(c32 * D + P * 32);
}

// Issue one K pair (2 + 2 b128) without waiting; the consumer waits at lgkmcnt(2).
// A 32-key group is 32 * 256 B. The second 64-key half starts at 64 * 256 B.
template <int Base>
__device__ __forceinline__ void issue_k_a(k_frag &f, uint32_t off) {
    if constexpr (Base == 0) {
        ds_b128<0>(f.a0, off);
        ds_b128<16>(f.a1, off);
    } else {
        static_assert(Base == 16384, "second key half");
        ds_b128<16384>(f.a0, off);
        ds_b128<16400>(f.a1, off);
    }
}
template <int Base>
__device__ __forceinline__ void issue_k_b(k_frag &f, uint32_t off) {
    if constexpr (Base == 0) {
        ds_b128<8192>(f.b0, off);
        ds_b128<8208>(f.b1, off);
    } else {
        static_assert(Base == 16384, "second key half");
        ds_b128<24576>(f.b0, off);
        ds_b128<24592>(f.b1, off);
    }
}
template <int Base>
__device__ __forceinline__ void issue_k_pair(k_frag &f, uint32_t off) {
    issue_k_a<Base>(f, off);
    issue_k_b<Base>(f, off);
}

// One QK pair: consume f at lgkmcnt(2) and issue the next pair's reads into it under the MFMAs.
template <bool Acc, int NextBase>
__device__ __forceinline__ void qk_step(s4_tile &s, k_frag &f, const i32x8 &qb, int nk0, uint32_t next_off) {
    fx16 &lo = nk0 ? s.c : s.a;
    fx16 &hi = nk0 ? s.d : s.b;
    asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(f.a0), "+v"(f.a1), "+v"(f.b0), "+v"(f.b1));
    if constexpr (Acc)
        lo = kh_mma(pack8(f.a0, f.a1), qb, lo);
    else
        lo = kh_mma0(pack8(f.a0, f.a1), qb);
    issue_k_a<NextBase>(f, next_off);
    asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(f.b0), "+v"(f.b1), "+v"(f.a0), "+v"(f.a1));
    if constexpr (Acc)
        hi = kh_mma(pack8(f.b0, f.b1), qb, hi);
    else
        hi = kh_mma0(pack8(f.b0, f.b1), qb);
    issue_k_b<NextBase>(f, next_off);
}

// Row max over a and b, read in place (their MFMAs have completed).
__device__ __forceinline__ float max2_local(fx16 &a, fx16 &b, float mx) {
    asm volatile("" : "+v"(a), "+v"(b), "+v"(mx));
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float ar = a[r], br = b[r];
        asm volatile("v_max3_f32 %0, %1, %2, %0" : "+v"(mx) : "v"(ar), "v"(br), "v"(a), "v"(b));
    }
    return mx;
}

// Last QK pair (no next-K reads); the row max of s.a, s.b runs under its first MFMA.
__device__ __forceinline__ void qk_tail(s4_tile &s, k_frag &f, const i32x8 &qb, int nk0, float *mx_ab) {
    fx16 &lo = nk0 ? s.c : s.a;
    fx16 &hi = nk0 ? s.d : s.b;
    asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(f.a0), "+v"(f.a1), "+v"(f.b0), "+v"(f.b1));
    lo = kh_mma(pack8(f.a0, f.a1), qb, lo);
    // Read a, b in their MFMA destinations: a copy could be hoisted above the third QK pair.
    SCHED_FENCE();
    *mx_ab = max2_local(s.a, s.b, *mx_ab);
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(f.b0), "+v"(f.b1));
    hi = kh_mma(pack8(f.b0, f.b1), qb, hi);
}

// Kept so the kernel can call the same preissue hook as d=128. The eight fragments are read inside PV.
struct pv_v_head {};

__device__ __forceinline__ pv_v_head preissue_pv_v(uint32_t, int) { return {}; }

// One 32-wide O fragment of a 64-key half. The group stride is Dv/16 tiles of 128 B. Fragment f is 2 tiles
// (256 B) past fragment f - 1, the same step d=64 and d=128 use.
template <int F>
__device__ __forceinline__ void mma_pv_frag(fx16 &acc, uint32_t a, i32x8 ps, int sb) {
    constexpr int S = (Dv / 16) * 128;
    constexpr int B = F * 256;
    v2i32 r0 = ds_tr8o<B + 0 * S>(a);
    v2i32 r1 = ds_tr8o<B + 1 * S>(a);
    v2i32 r2 = ds_tr8o<B + 2 * S>(a);
    v2i32 r3 = ds_tr8o<B + 3 * S>(a);
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3));
    acc = kh_mma_sb(pack_v2x4(r0, r1, r2, r3), ps, acc, sb);
}

__device__ __forceinline__ void mma_pv_half(o8_tile &o, uint32_t vbase, i32x8 ps, int nk0, int sb) {
    const uint32_t a = v_tr8_off(vbase, 0, nk0, 0);
    mma_pv_frag<0>(o.a, a, ps, sb);
    mma_pv_frag<1>(o.b, a, ps, sb);
    mma_pv_frag<2>(o.c, a, ps, sb);
    mma_pv_frag<3>(o.d, a, ps, sb);
    mma_pv_frag<4>(o.e, a, ps, sb);
    mma_pv_frag<5>(o.f, a, ps, sb);
    mma_pv_frag<6>(o.g, a, ps, sb);
    mma_pv_frag<7>(o.h, a, ps, sb);
}

__device__ __forceinline__ void mma_pv_lds_preissued(o8_tile &o, uint32_t vbase, i32x8 ps, int nk0, pv_v_head, int sb) {
    mma_pv_half(o, vbase, ps, nk0, sb);
}

// PV over one 64-key half, then the next tile's first K pair.
__device__ __forceinline__ void mma_pv_lds_khead(o8_tile &o, uint32_t vbase, i32x8 ps, int nk0, k_frag &kf,
                                                uint32_t k_next_off, int sb) {
    mma_pv_half(o, vbase, ps, nk0, sb);
    issue_k_pair<0>(kf, k_next_off);
    pin_kf(kf);
}

__device__ __forceinline__ void mask_s4(s4_tile &s, int q_start, int kb) {
    const int q_pos = q_start + (laneid() & 31);
    const int k_base = kb * KN;
    const int rb = ((laneid() >> 5) << 2);
    const float ninf = neg_inf();
    if (k_base + 0 + 31 > q_start)
        s.a = mask_half(s.a, rb, q_pos, k_base + 0, ninf);
    if (k_base + 32 + 31 > q_start)
        s.b = mask_half(s.b, rb, q_pos, k_base + 32, ninf);
    if (k_base + 64 + 31 > q_start)
        s.c = mask_half(s.c, rb, q_pos, k_base + 64, ninf);
    if (k_base + 96 + 31 > q_start)
        s.d = mask_half(s.d, rb, q_pos, k_base + 96, ninf);
}

// Four fp32 values to four e4m3 bytes (RNE).
__device__ __forceinline__ int pk_fp8_4(float a, float b, float c, float d) {
    const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}

// P is computed as 2^(x + LEAN_SHIFT) relative to the lazy row max mref; the shift keeps small P out of the
// e4m3 subnormals and cancels in O / l. The max is rescaled when it grows by more than LEAN_THR (log2 units).
constexpr float LEAN_SHIFT = 6.f, LEAN_THR = 0.125f;
// Centres the error of the piecewise-linear 2^x of the lean (e4m3-code) P.
constexpr float LEAN_BIAS = 0.35f;

// Lean P: one FMA gives the e4m3 code 8 * (scale * s - mref + LEAN_SHIFT) + 56 - LEAN_BIAS, a piecewise-linear 2^x.
__device__ __forceinline__ void p_code(fx16 &s, float c8, float b8) {
#pragma unroll
    for (int r = 0; r < 16; ++r)
        s[r] = __builtin_fmaf(s[r], c8, b8);
}

// Codes to bytes: v_cvt_pk_u8_f32 rounds to nearest even and saturates to [0, 255] (-inf and NaN give 0).
__device__ __forceinline__ int pk_code4(float a, float b, float c, float d) {
    unsigned w = __builtin_amdgcn_cvt_pk_u8_f32(a, 0, 0u);
    w = __builtin_amdgcn_cvt_pk_u8_f32(b, 1, w);
    w = __builtin_amdgcn_cvt_pk_u8_f32(c, 2, w);
    w = __builtin_amdgcn_cvt_pk_u8_f32(d, 3, w);
    return (int)w;
}

// P operand of one 64-key half from lean codes (dword j holds elements 4j..4j+3); lo and hi are dead after.
__device__ __forceinline__ i32x8 pack_code_consume(fx16 &lo, fx16 &hi) {
    i32x8 pa;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pa[j] = pk_code4(lo[4 * j], lo[4 * j + 1], lo[4 * j + 2], lo[4 * j + 3]);
        pa[j + 4] = pk_code4(hi[4 * j], hi[4 * j + 1], hi[4 * j + 2], hi[4 * j + 3]);
    }
    asm volatile("" : "+v"(pa) : "v"(lo), "v"(hi));
    asm volatile("" : "=v"(lo), "=v"(hi));
    return pa;
}

// Exact P: v_exp_f32 of scale * s + b, with b = LEAN_SHIFT - mref - block offset.
__device__ __forceinline__ void p_exp_shifted(fx16 &s, float c, float b) {
#pragma unroll
    for (int r = 0; r < 16; ++r)
        s[r] = exp2_hw(__builtin_fmaf(s[r], c, b));
}

// 0/1 selector (e4m3 1.0 = 0x38) for the row sum on the matrix core: read as a 16x16x128 B operand, the PV P
// operand puts queries n and n + 16 in lane groups of alternating parity, so every output of lane l is
// sum_k P[l & 31][k].
typedef float fx4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ i32x8 rowsum_sel() {
    const int l = laneid();
    const int v = (((l >> 4) ^ (l >> 2)) & 1) ? 0 : 0x38383838;
    return (i32x8){v, v, v, v, v, v, v, v};
}
// Row sum of one 64-key P block times its block scale 2^(sb - 127), applied in fp32 (the 16x16x128 MFMA's scale
// blocks pair queries n and n + 16, so it runs unscaled).
__device__ __forceinline__ float block_rowsum(const i32x8 &sel, const i32x8 &p, int sb) {
    const fx4 z = {};
    const fx4 r = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(sel, p, z, 0, 0, 0, 0, 0, 0);
    return r[0] * __int_as_float(sb << 23);
}

__device__ __forceinline__ float lane_max2(const fx16 &a, const fx16 &b) {
    float mx = neg_inf();
#pragma unroll
    for (int r = 0; r < 16; ++r)
        mx = max3(a[r], b[r], mx);
    return mx;
}

// Microscaled P: a 64-key block is coded relative to 2^off above the lazy max, off = floor(block max - mref)
// in [-127, 0], so a long tail of small P does not flush to zero; the scaled PV MFMA multiplies it back.
__device__ __forceinline__ int block_off(float raw_max, float scale, float mref) {
    const float d = __builtin_fmaf(raw_max, scale, -mref);
    return (int)fmaxf(fminf(floorf(d), 0.f), -127.f);
}

__device__ __forceinline__ i32x8 pack_p(const fx16 &lo, const fx16 &hi) {
    i32x8 pa;
    pa[0] = pk_fp8_4(lo[0], lo[1], lo[2], lo[3]);
    pa[1] = pk_fp8_4(lo[4], lo[5], lo[6], lo[7]);
    pa[2] = pk_fp8_4(lo[8], lo[9], lo[10], lo[11]);
    pa[3] = pk_fp8_4(lo[12], lo[13], lo[14], lo[15]);
    pa[4] = pk_fp8_4(hi[0], hi[1], hi[2], hi[3]);
    pa[5] = pk_fp8_4(hi[4], hi[5], hi[6], hi[7]);
    pa[6] = pk_fp8_4(hi[8], hi[9], hi[10], hi[11]);
    pa[7] = pk_fp8_4(hi[12], hi[13], hi[14], hi[15]);
    return pa;
}

// O / l to bf16 (A = V, B = P: the query stays in the lane, as in the BF16 store).
__device__ __forceinline__ void store_o_fp8_qrow(bf16 *O, int q_base, int M, const o8_tile &o, float l_, float ov,
                                                int seq_stride = Dv) {
    float inv = (l_ > 0.f) ? __builtin_amdgcn_rcpf(l_) * ov : 0.f;
    asm volatile("" : "+v"(inv));
    const int q = q_base + (laneid() & 31);
    if (q >= M)
        return;
    store_half(O, seq_stride, q, 0, mulsc(o.a, inv));
    store_half(O, seq_stride, q, 1, mulsc(o.b, inv));
    store_half(O, seq_stride, q, 2, mulsc(o.c, inv));
    store_half(O, seq_stride, q, 3, mulsc(o.d, inv));
    store_half(O, seq_stride, q, 4, mulsc(o.e, inv));
    store_half(O, seq_stride, q, 5, mulsc(o.f, inv));
    store_half(O, seq_stride, q, 6, mulsc(o.g, inv));
    store_half(O, seq_stride, q, 7, mulsc(o.h, inv));
}

} // namespace hk8_256
