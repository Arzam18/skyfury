// Skyfury, a self-taught NNUE chess engine.
// Copyright (C) 2026 Artanis
//
// This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
// Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
// option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// for more details.
//
// You should have received a copy of the GNU General Public License along with this program. If not, see
// <https://www.gnu.org/licenses/>.

#pragma once

#include "types.h"
#include "board.h"
#include "npz_io.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#define SKYFURY_NEON 1
#elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#define SKYFURY_NEON 0
#else
#define SKYFURY_NEON 0
#endif
#ifndef SKYFURY_NEON
#define SKYFURY_NEON 0
#endif
#include <vector>
#include <memory>
#include <type_traits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace skyfury {

constexpr int NNUE_N_FEAT = 768;
constexpr int NNUE_PAD = 768;
constexpr int NNUE_MAX_PIECES = 32;
constexpr int NNUE_N_BUCKETS = 8;
constexpr float NNUE_CP_SCALE = 400.0f;

// SIMD & Quantization tiers:
// - Accumulators stay int16 (~11-bit precision on [0, 1]) for drift-free incremental updates.
// - L1->L2 uses uint8 activations x int8 W2 weights (halves W2 from 64 KB -> 32 KB so it fits in L1d cache!).
// - With VNNI (__AVX512VNNI__ on Colab/GCP Xeons, __AVXVNNI__ on Intel 12th+ gen):
//     dpbusd accumulates u8[0..255] * i8[-127..127] directly into int32 (zero int16 saturation -> full 8-bit acts!).
// - Without VNNI (classic AVX2 / AVX-512BW):
//     maddubs_epi16 saturates pairs to int16, so u8 is bounded to [0..127] (127*127*2 = 32258 < 32767, zero saturation!).
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
#define SKYFURY_HAS_VNNI 1
constexpr int16_t NNUE_QA_ACT   = 255;
constexpr int     NNUE_QA_SHIFT = 3;
constexpr int16_t NNUE_QA       = 255 * 8; // 2040
constexpr int     NNUE_SC_SHIFT = 8;       // (255^2 + 128) >> 8 = 254 <= 255
constexpr int16_t NNUE_SC_ROUND = 128;
#else
#define SKYFURY_HAS_VNNI 0
constexpr int16_t NNUE_QA_ACT   = 127;
constexpr int     NNUE_QA_SHIFT = 4;
constexpr int16_t NNUE_QA       = 127 * 16; // 2032
constexpr int     NNUE_SC_SHIFT = 7;        // (127^2 + 64) >> 7 = 126 <= 127 (zero int16 sat in maddubs!)
constexpr int16_t NNUE_SC_ROUND = 64;
#endif

constexpr int   NNUE_MAX_OUT_BUCKETS = 8;
constexpr float NNUE_QA_F     = static_cast<float>(NNUE_QA);
constexpr float NNUE_QA_ACT_F = static_cast<float>(NNUE_QA_ACT);
constexpr float NNUE_QW2_MAX  = 127.0f;

// NNUE v4 (arch_ver = 4): Fast 2-pass leaf TH_u threat residual (H_th = 64, to_u only, int8 W_th = 295 KB = 1 cache line/tok)
// 16 tokens + bias <= 17 * 127 = 2,159 << 32,767 (zero int16 overflow).
// VNNI:     ((x*x + 32) >> 6) in [0..252] -> dpbusd (zero saturation)
// Non-VNNI: ((x*x + 64) >> 7) in [0..126] -> maddubs (126*127*2 = 32,004 < 32,767, zero saturation)
constexpr int     NNUE_TH_H        = 64;
constexpr int     NNUE_TH_N_TOK    = 4608; // 6 * 6 * 64 * 2 (enemy attacks + undefended bit)
constexpr int     NNUE_TH_MAX_TOK  = 16;
constexpr int     NNUE_TH_CHUNKS   = (2 * NNUE_TH_H) / 4; // 32
constexpr int16_t NNUE_TH_Q8       = 127;
constexpr float   NNUE_TH_Q8_F     = 127.0f;
#if SKYFURY_HAS_VNNI
constexpr int     NNUE_TH_SC_SHIFT = 6;
constexpr int16_t NNUE_TH_SC_ROUND = 32;
#else
constexpr int     NNUE_TH_SC_SHIFT = 7;
constexpr int16_t NNUE_TH_SC_ROUND = 64;
#endif

struct ThreatToBags {
    uint16_t to[2][NNUE_TH_MAX_TOK];
    int      cnt[2];
};

// Collect attacked enemy pieces and each side's full attack map. Preserve the training
// encoder's order when truncating: pawn directions first, then piece type and source square.
inline void extract_threats_to_u(const Board& b, ThreatToBags& out) {
    struct Hits {
        Bitboard targets;
        int attacker;
    };
    Hits hits[2][NNUE_TH_MAX_TOK];
    int count[2]{};
    Bitboard attacked[2]{};
    for (Color side : {WHITE, BLACK}) {
        const Bitboard own = b.by_color[side];
        const Bitboard enemy = b.by_color[~side];
        auto record = [&](int attacker, Bitboard attacks) {
            attacked[side] |= attacks;
            Bitboard targets = attacks & enemy;
            // Each group supplies at least one token, but later attackers still count as defenders.
            if (targets && count[side] < NNUE_TH_MAX_TOK)
                hits[side][count[side]++] = {targets, attacker};
        };
        const Bitboard pawns = b.by_type[PAWN] & own;
        if (side == WHITE) {
            record(PAWN - 1, (pawns & ~FILE_A_BB) << 7);
            record(PAWN - 1, (pawns & ~FILE_H_BB) << 9);
        } else {
            record(PAWN - 1, (pawns & ~FILE_A_BB) >> 9);
            record(PAWN - 1, (pawns & ~FILE_H_BB) >> 7);
        }
        Bitboard pieces = b.by_type[KNIGHT] & own;
        while (pieces) record(KNIGHT - 1, attacks::KNIGHT_ATTACKS[pop_lsb(pieces)]);
        pieces = b.by_type[BISHOP] & own;
        while (pieces) record(BISHOP - 1, attacks::bishop_attacks(pop_lsb(pieces), b.occ));
        pieces = b.by_type[ROOK] & own;
        while (pieces) record(ROOK - 1, attacks::rook_attacks(pop_lsb(pieces), b.occ));
        pieces = b.by_type[QUEEN] & own;
        while (pieces) {
            const int sq = pop_lsb(pieces);
            record(QUEEN - 1, attacks::bishop_attacks(sq, b.occ) | attacks::rook_attacks(sq, b.occ));
        }
        record(KING - 1, attacks::KING_ATTACKS[b.king_sq[side]]);
    }

    for (Color side : {WHITE, BLACK}) {
        int n = 0;
        for (int i = 0; i < count[side] && n < NNUE_TH_MAX_TOK; ++i) {
            Bitboard targets = hits[side][i].targets;
            while (targets && n < NNUE_TH_MAX_TOK) {
                const int sq = pop_lsb(targets);
                const int victim = b.piece_on[sq] - 1;
                const int relative_sq = side == WHITE ? sq : (sq ^ 56);
                const int undefended = ((attacked[~side] >> sq) & 1) == 0;
                out.to[side][n++] = ((hits[side][i].attacker * 6 + victim) * 64 + relative_sq) * 2 + undefended;
            }
        }
        out.cnt[side] = n;
    }
}

// King bucket of a square (same mapping as the training code):
// (sq & 7) // 2 + (4 if (sq >> 3) >= 2 else 0)
inline constexpr int king_bucket(int sq) {
    return ((sq & 7) >> 1) + (((sq >> 3) >= 2) ? 4 : 0);
}

inline constexpr int perspective_feat(Color persp, int bucket_off, Color piece_color, PieceType pt, int sq) {
    int side = (piece_color == persp) ? 0 : 6;
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    return bucket_off + ((static_cast<int>(pt) - 1 + side) << 6) + s;
}

// Feature indices, identical to the training code's feature encoder
inline void extract_features_padded(const Board& b, int16_t out[NNUE_MAX_PIECES]) {
    Color stm = b.stm;
    int flip = (stm == WHITE) ? 0 : 56;
    int idx = 0;
    for (int ci = 0; ci < 2; ++ci) {
        Color c = (ci == 0) ? WHITE : BLACK;
        int side = (c == stm) ? 0 : 6;
        for (int pt = 1; pt <= 6; ++pt) {
            int base = (pt - 1 + side) * 64;
            Bitboard bb = b.pieces(static_cast<PieceType>(pt), c);
            while (bb && idx < NNUE_MAX_PIECES) {
                int sq = pop_lsb(bb);
                out[idx++] = static_cast<int16_t>(base + (sq ^ flip));
            }
        }
    }
    while (idx < NNUE_MAX_PIECES) {
        out[idx++] = NNUE_PAD;
    }
}

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { allocate(n); }
    ~AlignedBuf() { free_buf(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr; o.count = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            free_buf();
            ptr = o.ptr; count = o.count;
            o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        free_buf();
        count = n;
        size_t bytes = ((n * sizeof(T) + 63) & ~size_t(63));
        if (bytes == 0) bytes = 64;
#if defined(_WIN32)
        ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
#elif defined(__ANDROID__)
        void* mem = nullptr;
        if (::posix_memalign(&mem, 64, bytes) != 0) mem = nullptr;
        ptr = static_cast<T*>(mem);
#else
        ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
#endif
        if (!ptr) {
            count = 0;
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, bytes);
    }

    void free_buf() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            count = 0;
        }
    }
};

struct NNUEWeights {
    int hidden = 512;
    int n_out_buckets = 1;
    int act_l1 = 0;         // 0 = CReLU, 1 = SCReLU
    int act_hidden = 0;     // 0 = CReLU, 1 = SCReLU on L2/L3
    size_t w2_bucket_stride = 0; // bytes/elements per output bucket in W2_blk_q

    // Quantized int16 feature transformer + blocked-4-input int8 L2: (OB, 2*H/4, 32, 4)
    AlignedBuf<int16_t> W1_q;       // (8 * 768, H) int16 scaled by NNUE_QA
    AlignedBuf<int16_t> b1_q;       // (H,) int16 scaled by NNUE_QA
    AlignedBuf<int8_t>  W2_blk_q;   // (OB * 2 * H / 4, 32, 4) int8 for Stockfish-style NNZ sparse broadcast dpbusd
    alignas(64) float w2_dequant[NNUE_MAX_OUT_BUCKETS][32]{};

    alignas(64) float b2[NNUE_MAX_OUT_BUCKETS][32]{};
    alignas(64) float W3[NNUE_MAX_OUT_BUCKETS][32 * 32]{};
    alignas(64) float b3[NNUE_MAX_OUT_BUCKETS][32]{};
    alignas(64) float W4[NNUE_MAX_OUT_BUCKETS][32]{};
    alignas(64) float b4[NNUE_MAX_OUT_BUCKETS]{};

    // Optional auxiliary king-attack head: predicts (attack_us, attack_them) in cp / 1000
    bool has_att_head = false;
    alignas(64) float W_att_us[NNUE_MAX_OUT_BUCKETS][32]{};
    alignas(64) float W_att_them[NNUE_MAX_OUT_BUCKETS][32]{};
    alignas(64) float b_att_us[NNUE_MAX_OUT_BUCKETS]{};
    alignas(64) float b_att_them[NNUE_MAX_OUT_BUCKETS]{};

    // Optional NNUE v4 threat residual branch (H_th = 64, to_u only, int8 W_th = 295 KB)
    bool has_threat = false;
    AlignedBuf<int8_t>  W_th_q;       // (4608, 64) int8 scaled by NNUE_TH_Q8
    alignas(64) int16_t b_th_q[NNUE_TH_H]{};
    AlignedBuf<int8_t>  W2_th_blk_q;  // (OB * 32 chunks, 32 outputs, 4 inputs) int8
    alignas(64) float   w2_th_dequant[NNUE_MAX_OUT_BUCKETS][32]{};

    // Optional draw head (v2.0 experiment): z = W_draw[ob] . h + b_draw[ob] on the same last hidden layer;
    // draw probability D = 2 min(E, 1-E) sigmoid(z), E = sigmoid(logit). Trained on self-play game outcomes.
    bool has_draw_head = false;
    alignas(64) float W_draw[NNUE_MAX_OUT_BUCKETS][32]{};
    alignas(64) float b_draw[NNUE_MAX_OUT_BUCKETS]{};

    void load(const std::string& path) {
        load_arrays(npz::load_npz(path), path);
    }

    void load_from_memory(const uint8_t* data, size_t size, const std::string& label = "<embedded>") {
        load_arrays(npz::load_npz_from_memory(data, size, label), label);
    }

    void load_arrays(const std::unordered_map<std::string, NpyArray>& arrays, const std::string& path) {
        auto req = [&](const std::string& k) -> const NpyArray& {
            auto it = arrays.find(k);
            if (it == arrays.end()) throw std::runtime_error("Missing key '" + k + "' in " + path);
            return it->second;
        };
        // Float tensors must be little-endian float32 with exactly the expected number of elements and enough bytes,
        // checked before any pointer into them is used.
        // Shapes are compared with size-1 dimensions removed, so (1, 1024, 32) and (1024, 32) both match a
        // one-bucket network, while a transposed (32, 1024) is rejected.
        auto squeeze = [](const std::vector<size_t>& sh) {
            std::vector<size_t> out;
            for (size_t d : sh) if (d != 1) out.push_back(d);
            return out;
        };
        auto req_f32 = [&](const std::string& k, const std::vector<size_t>& shape) -> const float* {
            const NpyArray& a = req(k);
            if (a.descr != "<f4")
                throw std::runtime_error("Array '" + k + "' must be float32 (<f4) in " + path);
            size_t expected = 1;
            for (size_t d : shape) expected *= d;
            if (squeeze(a.shape) != squeeze(shape) || a.num_elements() != expected ||
                a.data.size() < expected * sizeof(float))
                throw std::runtime_error("Array '" + k + "' has the wrong shape in " + path);
            return a.as<float>();
        };
        auto opt_int = [&](const std::string& k, int def_val) -> int {
            auto it = arrays.find(k);
            if (it == arrays.end()) return def_val;
            const auto& arr = it->second;
            const size_t n = arr.data.size();
            if (arr.descr == "<i4" && n >= 4) return static_cast<int>(arr.as<int32_t>()[0]);
            if (arr.descr == "<i8" && n >= 8) return static_cast<int>(arr.as<int64_t>()[0]);
            if (arr.descr == "<f4" && n >= 4) return static_cast<int>(std::lrintf(arr.as<float>()[0]));
            throw std::runtime_error("Array '" + k + "' must be a little-endian int32, int64 or float32 scalar in " + path);
        };

        n_out_buckets = opt_int("n_out_buckets", 1);
        act_l1        = opt_int("act_l1", 0);
        act_hidden    = opt_int("act_hidden", 0);
        if (n_out_buckets < 1 || n_out_buckets > NNUE_MAX_OUT_BUCKETS)
            throw std::runtime_error("Unsupported n_out_buckets in " + path);

        const auto& w1 = req("W1");
        if (w1.shape.size() != 2 || w1.shape[0] != NNUE_N_BUCKETS * NNUE_N_FEAT)
            throw std::runtime_error("Unexpected W1 shape in " + path);
        if (w1.shape[1] == 0 || w1.shape[1] % 32 != 0 || w1.shape[1] > 1024)
            throw std::runtime_error("NNUE hidden size must be a multiple of 32 <= 1024");
        const int H = static_cast<int>(w1.shape[1]);
        const size_t OB = static_cast<size_t>(n_out_buckets);

        // Validate every required tensor before changing any member, so a bad file leaves nothing half-loaded.
        const size_t Hs = static_cast<size_t>(H);
        const float* w1_f   = req_f32("W1", {size_t(NNUE_N_BUCKETS) * NNUE_N_FEAT, Hs});
        const float* b1_f   = req_f32("b1", {Hs});
        const float* w2_all = req_f32("W2", {OB, 2 * Hs, 32});
        const float* b2_all = req_f32("b2", {OB, 32});
        const float* w3_all = req_f32("W3", {OB, 32, 32});
        const float* b3_all = req_f32("b3", {OB, 32});
        const float* w4_all = req_f32("W4", {OB, 32});
        const float* b4_all = req_f32("b4", {OB});
        const bool load_threat = opt_int("arch_ver", 3) >= 4 || arrays.count("th_W") != 0;
        const float* tw_f = nullptr;
        const float* tb_f = nullptr;
        const float* tw2_all = nullptr;
        if (load_threat) {
            tw_f = req_f32("th_W", {NNUE_TH_N_TOK, NNUE_TH_H});
            tb_f = req_f32("th_b", {NNUE_TH_H});
            tw2_all = req_f32("th_W2", {OB, 2 * NNUE_TH_H, 32});
        }
        hidden = H;

        size_t n_w1 = w1.num_elements();
        W1_q.allocate(n_w1);
        for (size_t i = 0; i < n_w1; ++i) {
            float v = std::max(-15.5f, std::min(15.5f, w1_f[i])) * NNUE_QA_F;
            W1_q.ptr[i] = static_cast<int16_t>(std::lrintf(v));
        }

        b1_q.allocate(hidden);
        for (int i = 0; i < hidden; ++i) {
            float v = std::max(-15.5f, std::min(15.5f, b1_f[i])) * NNUE_QA_F;
            b1_q.ptr[i] = static_cast<int16_t>(std::lrintf(v));
        }

        // Pack W2 (OB, 2*H, 32) -> W2_blk_q (OB, 2*H/4, 32, 4) with per-column dynamic int8 scale
        const int n_chunks = (2 * hidden) / 4;
        w2_bucket_stride = size_t(n_chunks) * 128;
        W2_blk_q.allocate(size_t(n_out_buckets) * w2_bucket_stride);

        const float screlu_dequant_mult = static_cast<float>(1 << NNUE_SC_SHIFT) / (NNUE_QA_ACT_F * NNUE_QA_ACT_F);

        for (int ob = 0; ob < n_out_buckets; ++ob) {
            const float* w2_f = w2_all + size_t(ob) * size_t(2 * hidden) * 32;
            int8_t* w2_dst = W2_blk_q.ptr + size_t(ob) * w2_bucket_stride;
            float inv_scale[32];
            for (int col = 0; col < 32; ++col) {
                float absmax = 1e-8f;
                for (int row = 0; row < 2 * hidden; ++row) {
                    absmax = std::max(absmax, std::fabs(w2_f[row * 32 + col]));
                }
                float col_scale = absmax / NNUE_QW2_MAX;
                inv_scale[col] = 1.0f / col_scale;
                w2_dequant[ob][col] = (act_l1 == 1) ? (col_scale * screlu_dequant_mult) : (col_scale / NNUE_QA_ACT_F);
            }
            for (int c = 0; c < n_chunks; ++c) {
                int8_t* blk = w2_dst + size_t(c) * 128;
                for (int col = 0; col < 32; ++col) {
                    float isc = inv_scale[col];
                    int8_t* dst = blk + col * 4;
                    for (int r = 0; r < 4; ++r) {
                        long q = std::lrintf(w2_f[(4 * c + r) * 32 + col] * isc);
                        dst[r] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
                    }
                }
            }
        }

        for (int ob = 0; ob < n_out_buckets; ++ob) {
            std::memcpy(b2[ob], b2_all + ob * 32, 32 * sizeof(float));
            std::memcpy(W3[ob], w3_all + ob * 32 * 32, 32 * 32 * sizeof(float));
            std::memcpy(b3[ob], b3_all + ob * 32, 32 * sizeof(float));
            std::memcpy(W4[ob], w4_all + ob * 32, 32 * sizeof(float));
            b4[ob] = b4_all[ob];
        }

        has_att_head = false;
        auto it_wa = arrays.find("W_att");
        auto it_ba = arrays.find("b_att");
        if (it_wa != arrays.end() && it_ba != arrays.end() &&
            it_wa->second.descr == "<f4" && it_ba->second.descr == "<f4" &&
            it_wa->second.num_elements() == size_t(n_out_buckets) * 64 &&
            it_ba->second.num_elements() == size_t(n_out_buckets) * 2 &&
            it_wa->second.data.size() >= size_t(n_out_buckets) * 64 * sizeof(float) &&
            it_ba->second.data.size() >= size_t(n_out_buckets) * 2 * sizeof(float)) {
            const float* wa_all = it_wa->second.as<float>();
            const float* ba_all = it_ba->second.as<float>();
            bool transposed_v2 = (n_out_buckets == 1 && it_wa->second.shape.size() == 2 &&
                                  it_wa->second.shape[0] == 2 && it_wa->second.shape[1] == 32);
            for (int ob = 0; ob < n_out_buckets; ++ob) {
                const float* wa = wa_all + ob * 64;
                const float* ba = ba_all + ob * 2;
                if (transposed_v2) {
                    std::memcpy(W_att_us[ob], wa, 32 * sizeof(float));
                    std::memcpy(W_att_them[ob], wa + 32, 32 * sizeof(float));
                } else {
                    for (int i = 0; i < 32; ++i) {
                        W_att_us[ob][i]   = wa[2 * i + 0];
                        W_att_them[ob][i] = wa[2 * i + 1];
                    }
                }
                b_att_us[ob] = ba[0];
                b_att_them[ob] = ba[1];
            }
            has_att_head = true;
        }

        has_threat = load_threat;
        if (has_threat) {
            W_th_q.allocate(size_t(NNUE_TH_N_TOK) * NNUE_TH_H);
            for (size_t i = 0; i < size_t(NNUE_TH_N_TOK) * NNUE_TH_H; ++i) {
                float v = std::max(-1.0f, std::min(1.0f, tw_f[i])) * NNUE_TH_Q8_F;
                long q = std::lrintf(v);
                W_th_q.ptr[i] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
            }
            for (int j = 0; j < NNUE_TH_H; ++j) {
                float v = std::max(-1.0f, std::min(1.0f, tb_f[j])) * NNUE_TH_Q8_F;
                b_th_q[j] = static_cast<int16_t>(std::lrintf(v));
            }

            const size_t th_stride = size_t(NNUE_TH_CHUNKS) * 128;
            W2_th_blk_q.allocate(size_t(n_out_buckets) * th_stride);
            const float th_screlu_dq = static_cast<float>(1 << NNUE_TH_SC_SHIFT) / (NNUE_TH_Q8_F * NNUE_TH_Q8_F);

            for (int ob = 0; ob < n_out_buckets; ++ob) {
                const float* w2_f = tw2_all + size_t(ob) * size_t(2 * NNUE_TH_H) * 32;
                int8_t* w2_dst = W2_th_blk_q.ptr + size_t(ob) * th_stride;
                float inv_scale[32];
                for (int col = 0; col < 32; ++col) {
                    float absmax = 1e-8f;
                    for (int row = 0; row < 2 * NNUE_TH_H; ++row)
                        absmax = std::max(absmax, std::fabs(w2_f[row * 32 + col]));
                    float col_scale = absmax / NNUE_QW2_MAX;
                    inv_scale[col] = 1.0f / col_scale;
                    w2_th_dequant[ob][col] = col_scale * th_screlu_dq;
                }
                for (int c = 0; c < NNUE_TH_CHUNKS; ++c) {
                    int8_t* blk = w2_dst + size_t(c) * 128;
                    for (int col = 0; col < 32; ++col) {
                        float isc = inv_scale[col];
                        int8_t* dst = blk + col * 4;
                        for (int r = 0; r < 4; ++r) {
                            long q = std::lrintf(w2_f[(4 * c + r) * 32 + col] * isc);
                            dst[r] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
                        }
                    }
                }
            }
        }

        has_draw_head = false;
        auto it_wd = arrays.find("W_draw");
        auto it_bd = arrays.find("b_draw");
        if (it_wd != arrays.end() && it_bd != arrays.end()) {
            const float* wd = req_f32("W_draw", {OB, 32});
            const float* bd = req_f32("b_draw", {OB});
            for (int ob = 0; ob < n_out_buckets; ++ob) {
                std::memcpy(W_draw[ob], wd + ob * 32, 32 * sizeof(float));
                b_draw[ob] = bd[ob];
            }
            has_draw_head = true;
        }
    }
};

struct NnzTable {
    alignas(64) uint16_t idx[256][8];
    uint8_t cnt[256];
    constexpr NnzTable() : idx{}, cnt{} {
        for (int m = 0; m < 256; ++m) {
            int c = 0;
            for (int b = 0; b < 8; ++b) {
                if (m & (1 << b)) idx[m][c++] = static_cast<uint16_t>(b);
            }
            cnt[m] = static_cast<uint8_t>(c);
        }
    }
};
inline constexpr NnzTable NNZ_TABLE{};

// Thread-local incremental int16 accumulator stack + Finny king-bucket cache
class NNUEEvaluator {
public:
    static constexpr int MAX_H = 1024;
    static constexpr int STACK_SZ = MAX_PLY + 16;

    struct StackNode {
        alignas(64) int16_t acc[2][MAX_H];
        bool computed[2]{false, false};
        int bucket[2]{0, 0};
        DirtyPiece dp;
    };

    struct FinnySlot {
        alignas(64) int16_t acc[MAX_H];
        Bitboard by_type[7]{};
        Bitboard by_color[2]{};
        bool valid = false;
    };

    const NNUEWeights* weights = nullptr;
    int top = 0;
    std::unique_ptr<StackNode[]> stack;
    std::unique_ptr<FinnySlot[]> finny;

    NNUEEvaluator() {
        stack = std::make_unique<StackNode[]>(STACK_SZ);
        finny = std::make_unique<FinnySlot[]>(2 * NNUE_N_BUCKETS);
    }

    void bind(const NNUEWeights* w) {
        weights = w;
        invalidate_finny();
    }

    void invalidate_finny() {
        for (int i = 0; i < 2 * NNUE_N_BUCKETS; ++i) finny[i].valid = false;
    }

    // SIMD feature-transformer vector ops (wrapping add/sub for strict associativity, drift-free)
    inline void vec_copy(int16_t* dst, const int16_t* src, int H) const {
#if defined(__AVX512BW__)
        for (int i = 0; i < H; i += 32)
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i),
                               _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i)));
#elif SKYFURY_NEON
        for (int i = 0; i < H; i += 8)
            vst1q_s16(dst + i, vld1q_s16(src + i));
#elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
        for (int i = 0; i < H; i += 16)
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i),
                               _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)));
#else
        for (int i = 0; i < H; ++i) dst[i] = src[i];
#endif
    }

    inline void vec_add(int16_t* dst, const int16_t* w, int H) const {
#if defined(__AVX512BW__)
        for (int i = 0; i < H; i += 32) {
            __m512i a = _mm512_load_si512(reinterpret_cast<const __m512i*>(dst + i));
            __m512i b = _mm512_load_si512(reinterpret_cast<const __m512i*>(w + i));
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_add_epi16(a, b));
        }
#elif SKYFURY_NEON
        for (int i = 0; i < H; i += 8)
            vst1q_s16(dst + i, vaddq_s16(vld1q_s16(dst + i), vld1q_s16(w + i)));
#elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
        for (int i = 0; i < H; i += 16) {
            __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
        }
#else
        for (int i = 0; i < H; ++i) dst[i] = static_cast<int16_t>(static_cast<uint16_t>(dst[i]) + static_cast<uint16_t>(w[i]));
#endif
    }

    inline void vec_sub(int16_t* dst, const int16_t* w, int H) const {
#if defined(__AVX512BW__)
        for (int i = 0; i < H; i += 32) {
            __m512i a = _mm512_load_si512(reinterpret_cast<const __m512i*>(dst + i));
            __m512i b = _mm512_load_si512(reinterpret_cast<const __m512i*>(w + i));
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_sub_epi16(a, b));
        }
#elif SKYFURY_NEON
        for (int i = 0; i < H; i += 8)
            vst1q_s16(dst + i, vsubq_s16(vld1q_s16(dst + i), vld1q_s16(w + i)));
#elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
        for (int i = 0; i < H; i += 16) {
            __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a, b));
        }
#else
        for (int i = 0; i < H; ++i) dst[i] = static_cast<int16_t>(static_cast<uint16_t>(dst[i]) - static_cast<uint16_t>(w[i]));
#endif
    }

    inline void vec_add1_sub1(int16_t* dst, const int16_t* src,
                              const int16_t* w_add, const int16_t* w_sub, int H) const {
#if defined(__AVX512BW__)
        for (int i = 0; i < H; i += 32) {
            __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i));
            v = _mm512_add_epi16(v, _mm512_load_si512(reinterpret_cast<const __m512i*>(w_add + i)));
            v = _mm512_sub_epi16(v, _mm512_load_si512(reinterpret_cast<const __m512i*>(w_sub + i)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
#elif SKYFURY_NEON
        for (int i = 0; i < H; i += 8) {
            int16x8_t v = vaddq_s16(vld1q_s16(src + i), vld1q_s16(w_add + i));
            v = vsubq_s16(v, vld1q_s16(w_sub + i));
            vst1q_s16(dst + i, v);
        }
#elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
        for (int i = 0; i < H; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_add + i)));
            v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_sub + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
#else
        for (int i = 0; i < H; ++i) dst[i] = static_cast<int16_t>(static_cast<uint16_t>(src[i]) + static_cast<uint16_t>(w_add[i]) - static_cast<uint16_t>(w_sub[i]));
#endif
    }

    inline void vec_add1_sub2(int16_t* dst, const int16_t* src,
                              const int16_t* w_add, const int16_t* w_sub1, const int16_t* w_sub2, int H) const {
#if defined(__AVX512BW__)
        for (int i = 0; i < H; i += 32) {
            __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i));
            v = _mm512_add_epi16(v, _mm512_load_si512(reinterpret_cast<const __m512i*>(w_add + i)));
            v = _mm512_sub_epi16(v, _mm512_load_si512(reinterpret_cast<const __m512i*>(w_sub1 + i)));
            v = _mm512_sub_epi16(v, _mm512_load_si512(reinterpret_cast<const __m512i*>(w_sub2 + i)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
#elif SKYFURY_NEON
        for (int i = 0; i < H; i += 8) {
            int16x8_t v = vaddq_s16(vld1q_s16(src + i), vld1q_s16(w_add + i));
            v = vsubq_s16(v, vld1q_s16(w_sub1 + i));
            v = vsubq_s16(v, vld1q_s16(w_sub2 + i));
            vst1q_s16(dst + i, v);
        }
#elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
        for (int i = 0; i < H; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_add + i)));
            v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_sub1 + i)));
            v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_sub2 + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
#else
        for (int i = 0; i < H; ++i) dst[i] = static_cast<int16_t>(static_cast<uint16_t>(src[i]) + static_cast<uint16_t>(w_add[i]) - static_cast<uint16_t>(w_sub1[i]) - static_cast<uint16_t>(w_sub2[i]));
#endif
    }

    // Register-tiled full refresh and Finny differential refresh (loads & stores slot.acc ONCE per tile!)
    void refresh_perspective(Color persp, int bkt, const Board& b, int16_t* dst) {
        const int H = weights->hidden;
        const int16_t* W1 = weights->W1_q.ptr;
        const int bkt_off = bkt * NNUE_N_FEAT;
        FinnySlot& slot = finny[persp * NNUE_N_BUCKETS + bkt];

        // FEN input can occupy all 64 squares. Each old or new piece occurs at most once.
        const int16_t* add_ptrs[64];
        const int16_t* sub_ptrs[64];
        int n_add = 0, n_sub = 0;
        const int16_t* base_src = nullptr;

        if (!slot.valid) {
            base_src = weights->b1_q.ptr;
            for (int c = 0; c < 2; ++c) {
                Color col = static_cast<Color>(c);
                for (int pt = 1; pt <= 6; ++pt) {
                    Bitboard bb = b.pieces(static_cast<PieceType>(pt), col);
                    while (bb) {
                        int sq = pop_lsb(bb);
                        int feat = perspective_feat(persp, bkt_off, col, static_cast<PieceType>(pt), sq);
                        add_ptrs[n_add++] = W1 + size_t(feat) * H;
                    }
                }
                slot.by_color[c] = b.by_color[c];
            }
            for (int pt = 1; pt <= 6; ++pt) slot.by_type[pt] = b.by_type[pt];
            slot.valid = true;
        } else {
            base_src = slot.acc;
            for (int c = 0; c < 2; ++c) {
                Color col = static_cast<Color>(c);
                for (int pt = 1; pt <= 6; ++pt) {
                    Bitboard old_bb = slot.by_type[pt] & slot.by_color[c];
                    Bitboard new_bb = b.by_type[pt] & b.by_color[c];
                    Bitboard added = new_bb & ~old_bb;
                    Bitboard removed = old_bb & ~new_bb;
                    while (added) {
                        int sq = pop_lsb(added);
                        int feat = perspective_feat(persp, bkt_off, col, static_cast<PieceType>(pt), sq);
                        add_ptrs[n_add++] = W1 + size_t(feat) * H;
                    }
                    while (removed) {
                        int sq = pop_lsb(removed);
                        int feat = perspective_feat(persp, bkt_off, col, static_cast<PieceType>(pt), sq);
                        sub_ptrs[n_sub++] = W1 + size_t(feat) * H;
                    }
                }
            }
            for (int c = 0; c < 2; ++c) slot.by_color[c] = b.by_color[c];
            for (int pt = 1; pt <= 6; ++pt) slot.by_type[pt] = b.by_type[pt];
        }

        if (n_add == 0 && n_sub == 0) {
            if (base_src != slot.acc) vec_copy(slot.acc, base_src, H);
            vec_copy(dst, slot.acc, H);
            return;
        }

        int i = 0;
#if defined(__AVX512BW__)
        for (; i + 256 <= H; i += 256) {
            __m512i r0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 0));
            __m512i r1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 32));
            __m512i r2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 64));
            __m512i r3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 96));
            __m512i r4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 128));
            __m512i r5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 160));
            __m512i r6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 192));
            __m512i r7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i + 224));
            for (int k = 0; k < n_add; ++k) {
                const int16_t* p = add_ptrs[k] + i;
                r0 = _mm512_add_epi16(r0, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 0)));
                r1 = _mm512_add_epi16(r1, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 32)));
                r2 = _mm512_add_epi16(r2, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 64)));
                r3 = _mm512_add_epi16(r3, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 96)));
                r4 = _mm512_add_epi16(r4, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 128)));
                r5 = _mm512_add_epi16(r5, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 160)));
                r6 = _mm512_add_epi16(r6, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 192)));
                r7 = _mm512_add_epi16(r7, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 224)));
            }
            for (int k = 0; k < n_sub; ++k) {
                const int16_t* p = sub_ptrs[k] + i;
                r0 = _mm512_sub_epi16(r0, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 0)));
                r1 = _mm512_sub_epi16(r1, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 32)));
                r2 = _mm512_sub_epi16(r2, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 64)));
                r3 = _mm512_sub_epi16(r3, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 96)));
                r4 = _mm512_sub_epi16(r4, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 128)));
                r5 = _mm512_sub_epi16(r5, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 160)));
                r6 = _mm512_sub_epi16(r6, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 192)));
                r7 = _mm512_sub_epi16(r7, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + 224)));
            }
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 0),   r0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 32),  r1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 64),  r2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 96),  r3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 128), r4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 160), r5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 192), r6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i + 224), r7);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 0),   r0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 32),  r1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 64),  r2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 96),  r3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 128), r4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 160), r5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 192), r6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i + 224), r7);
        }
        for (; i < H; i += 32) {
            __m512i r0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(base_src + i));
            for (int k = 0; k < n_add; ++k) r0 = _mm512_add_epi16(r0, _mm512_load_si512(reinterpret_cast<const __m512i*>(add_ptrs[k] + i)));
            for (int k = 0; k < n_sub; ++k) r0 = _mm512_sub_epi16(r0, _mm512_load_si512(reinterpret_cast<const __m512i*>(sub_ptrs[k] + i)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(slot.acc + i), r0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), r0);
        }
#elif SKYFURY_NEON
        for (; i < H; i += 8) {
            int16x8_t v = vld1q_s16(base_src + i);
            for (int k = 0; k < n_add; ++k)
                v = vaddq_s16(v, vld1q_s16(add_ptrs[k] + i));
            for (int k = 0; k < n_sub; ++k)
                v = vsubq_s16(v, vld1q_s16(sub_ptrs[k] + i));
            vst1q_s16(slot.acc + i, v);
            vst1q_s16(dst + i, v);
        }
#else
        for (; i + 128 <= H; i += 128) {
            __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 0));
            __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 16));
            __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 32));
            __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 48));
            __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 64));
            __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 80));
            __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 96));
            __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i + 112));
            for (int k = 0; k < n_add; ++k) {
                const int16_t* p = add_ptrs[k] + i;
                r0 = _mm256_add_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 0)));
                r1 = _mm256_add_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 16)));
                r2 = _mm256_add_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 32)));
                r3 = _mm256_add_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 48)));
                r4 = _mm256_add_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 64)));
                r5 = _mm256_add_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 80)));
                r6 = _mm256_add_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 96)));
                r7 = _mm256_add_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 112)));
            }
            for (int k = 0; k < n_sub; ++k) {
                const int16_t* p = sub_ptrs[k] + i;
                r0 = _mm256_sub_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 0)));
                r1 = _mm256_sub_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 16)));
                r2 = _mm256_sub_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 32)));
                r3 = _mm256_sub_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 48)));
                r4 = _mm256_sub_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 64)));
                r5 = _mm256_sub_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 80)));
                r6 = _mm256_sub_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 96)));
                r7 = _mm256_sub_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 112)));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 0),   r0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 16),  r1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 32),  r2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 48),  r3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 64),  r4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 80),  r5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 96),  r6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i + 112), r7);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0),   r0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16),  r1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32),  r2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48),  r3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64),  r4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 80),  r5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96),  r6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 112), r7);
        }
        for (; i < H; i += 16) {
            __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_src + i));
            for (int k = 0; k < n_add; ++k) r0 = _mm256_add_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_ptrs[k] + i)));
            for (int k = 0; k < n_sub; ++k) r0 = _mm256_sub_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_ptrs[k] + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + i), r0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), r0);
        }
#endif
    }

    void reset_root(const Board& b) {
        top = 0;
        if (!weights) return;
        StackNode& node = stack[0];
        node.bucket[WHITE] = king_bucket(b.king_sq[WHITE]);
        node.bucket[BLACK] = king_bucket(b.king_sq[BLACK] ^ 56);
        node.dp.count = 0;
        refresh_perspective(WHITE, node.bucket[WHITE], b, node.acc[WHITE]);
        refresh_perspective(BLACK, node.bucket[BLACK], b, node.acc[BLACK]);
        node.computed[WHITE] = true;
        node.computed[BLACK] = true;
    }

    inline void push_move(const DirtyPiece& dp, int w_ksq, int b_ksq) {
        if (!weights) return;
        StackNode& next = stack[++top];
        next.dp = dp;
        next.bucket[WHITE] = king_bucket(w_ksq);
        next.bucket[BLACK] = king_bucket(b_ksq ^ 56);
        next.computed[WHITE] = false;
        next.computed[BLACK] = false;
    }

    inline void push_null() {
        if (!weights) return;
        StackNode& prev = stack[top];
        StackNode& next = stack[++top];
        next.dp.count = 0;
        next.bucket[WHITE] = prev.bucket[WHITE];
        next.bucket[BLACK] = prev.bucket[BLACK];
        next.computed[WHITE] = false;
        next.computed[BLACK] = false;
    }

    inline void pop() {
        if (weights && top > 0) --top;
    }

    inline void ensure_computed(Color persp, const Board& b) {
        StackNode& cur = stack[top];
        if (cur.computed[persp]) return;

        const int target_bkt = cur.bucket[persp];
        int anc = top - 1;
        while (anc >= 0 && stack[anc].bucket[persp] == target_bkt && !stack[anc].computed[persp]) {
            --anc;
        }

        if (anc < 0 || stack[anc].bucket[persp] != target_bkt) {
            refresh_perspective(persp, target_bkt, b, cur.acc[persp]);
            cur.computed[persp] = true;
            return;
        }

        const int H = weights->hidden;
        const int16_t* W1 = weights->W1_q.ptr;
        const int bkt_off = target_bkt * NNUE_N_FEAT;

        for (int k = anc + 1; k <= top; ++k) {
            StackNode& prev = stack[k - 1];
            StackNode& dst = stack[k];
            const DirtyPiece& dp = dst.dp;

            if (dp.count == 0) {
                vec_copy(dst.acc[persp], prev.acc[persp], H);
            } else if (dp.count == 2 && !dp.added[0] && dp.added[1]) {
                int f_sub = perspective_feat(persp, bkt_off, dp.color[0], dp.pt[0], dp.sq[0]);
                int f_add = perspective_feat(persp, bkt_off, dp.color[1], dp.pt[1], dp.sq[1]);
                vec_add1_sub1(dst.acc[persp], prev.acc[persp],
                              W1 + size_t(f_add) * H, W1 + size_t(f_sub) * H, H);
            } else if (dp.count == 3 && !dp.added[0] && !dp.added[1] && dp.added[2]) {
                int f_s1  = perspective_feat(persp, bkt_off, dp.color[0], dp.pt[0], dp.sq[0]);
                int f_s2  = perspective_feat(persp, bkt_off, dp.color[1], dp.pt[1], dp.sq[1]);
                int f_add = perspective_feat(persp, bkt_off, dp.color[2], dp.pt[2], dp.sq[2]);
                vec_add1_sub2(dst.acc[persp], prev.acc[persp],
                              W1 + size_t(f_add) * H, W1 + size_t(f_s1) * H, W1 + size_t(f_s2) * H, H);
            } else {
                vec_copy(dst.acc[persp], prev.acc[persp], H);
                for (int i = 0; i < dp.count; ++i) {
                    int feat = perspective_feat(persp, bkt_off, dp.color[i], dp.pt[i], dp.sq[i]);
                    if (dp.added[i]) vec_add(dst.acc[persp], W1 + size_t(feat) * H, H);
                    else             vec_sub(dst.acc[persp], W1 + size_t(feat) * H, H);
                }
            }
            dst.computed[persp] = true;
        }
    }

    // Compute NNUE v4 threat L2 delta (32 floats) via fast 2-pass att_by[2] + int8 W_th_q (295 KB)
    inline void eval_threat_l2_delta(const Board& b, int ob, float out[32]) const {
#if SKYFURY_NEON
        ThreatToBags bags;
        extract_threats_to_u(b, bags);
        alignas(16) uint8_t act[2 * NNUE_TH_H];

        const int8_t* W = weights->W_th_q.ptr;
        const int16_t* bq = weights->b_th_q;
        const int us = static_cast<int>(b.stm);
        const int th = us ^ 1;

        auto accum_pack = [&](const uint16_t* toks, int cnt, uint8_t* dst) {
            int16x8_t accum[8];
            for (int v = 0; v < 8; ++v) accum[v] = vld1q_s16(bq + v * 8);
            for (int k = 0; k < cnt; ++k) {
                const int8_t* row = W + size_t(toks[k]) * NNUE_TH_H;
                for (int v = 0; v < 8; ++v) {
                    int8x8_t w8 = vld1_s8(row + v * 8);
                    accum[v] = vaddq_s16(accum[v], vmovl_s8(w8));
                }
            }
            const int16x8_t zero = vdupq_n_s16(0);
            const int16x8_t vmax = vdupq_n_s16(NNUE_TH_Q8);
            const int16x8_t round = vdupq_n_s16(NNUE_TH_SC_ROUND);
            for (int v = 0; v < 8; ++v) {
                int16x8_t q = vminq_s16(vmaxq_s16(accum[v], zero), vmax);
                q = vshrq_n_s16(vaddq_s16(vmulq_s16(q, q), round), NNUE_TH_SC_SHIFT);
                vst1_u8(dst + v * 8, vmovn_u16(vreinterpretq_u16_s16(q)));
            }
        };

        accum_pack(bags.to[us], bags.cnt[us], act);
        accum_pack(bags.to[th], bags.cnt[th], act + NNUE_TH_H);

        const int8_t* wbase = weights->W2_th_blk_q.ptr + size_t(ob) * NNUE_TH_CHUNKS * 128;
        const float* dq = weights->w2_th_dequant[ob];
        alignas(16) int32_t sums[32]{};
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc[8];
        for (int g = 0; g < 8; ++g) acc[g] = vdupq_n_s32(0);
        for (int c = 0; c < NNUE_TH_CHUNKS; ++c) {
            uint32_t packed;
            std::memcpy(&packed, act + c * 4, sizeof(packed));
            const int8x16_t av = vreinterpretq_s8_u32(vdupq_n_u32(packed));
            const int8_t* block = wbase + size_t(c) * 128;
            for (int g = 0; g < 8; ++g)
                acc[g] = vdotq_s32(acc[g], av, vld1q_s8(block + g * 16));
        }
        for (int g = 0; g < 8; ++g) vst1q_s32(sums + g * 4, acc[g]);
#else
        for (int c = 0; c < NNUE_TH_CHUNKS; ++c) {
            const int8_t* block = wbase + size_t(c) * 128;
            for (int g = 0; g < 32; ++g) {
                int sum = sums[g];
                for (int r = 0; r < 4; ++r)
                    sum += int(act[c * 4 + r]) * int(block[g * 4 + r]);
                sums[g] = sum;
            }
        }
#endif
        for (int i = 0; i < 32; i += 4) {
            float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sums + i)), vld1q_f32(dq + i));
            vst1q_f32(out + i, v);
        }
#else
        ThreatToBags bags;
        extract_threats_to_u(b, bags);
        alignas(64) uint8_t act[2 * NNUE_TH_H];

        const int8_t* W = weights->W_th_q.ptr;
        const int16_t* bq = weights->b_th_q;
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi16(NNUE_TH_Q8);
        const __m256i vrnd = _mm256_set1_epi16(NNUE_TH_SC_ROUND);

        auto accum_pack = [&](const uint16_t* toks, int cnt, uint8_t* dst) {
            __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bq + 0));
            __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bq + 16));
            __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bq + 32));
            __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bq + 48));
            for (int k = 0; k < cnt; ++k) {
                if (k + 2 < cnt) _mm_prefetch(reinterpret_cast<const char*>(W + size_t(toks[k + 2]) * NNUE_TH_H), _MM_HINT_T0);
                const __m128i* p = reinterpret_cast<const __m128i*>(W + size_t(toks[k]) * NNUE_TH_H);
                r0 = _mm256_add_epi16(r0, _mm256_cvtepi8_epi16(_mm_load_si128(p + 0)));
                r1 = _mm256_add_epi16(r1, _mm256_cvtepi8_epi16(_mm_load_si128(p + 1)));
                r2 = _mm256_add_epi16(r2, _mm256_cvtepi8_epi16(_mm_load_si128(p + 2)));
                r3 = _mm256_add_epi16(r3, _mm256_cvtepi8_epi16(_mm_load_si128(p + 3)));
            }
            auto pack2 = [&](__m256i lo, __m256i hi, uint8_t* pdst) {
                lo = _mm256_min_epi16(_mm256_max_epi16(lo, zero), vmax);
                hi = _mm256_min_epi16(_mm256_max_epi16(hi, zero), vmax);
                lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(lo, lo), vrnd), NNUE_TH_SC_SHIFT);
                hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(hi, hi), vrnd), NNUE_TH_SC_SHIFT);
                _mm256_store_si256(reinterpret_cast<__m256i*>(pdst),
                                   _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8));
            };
            pack2(r0, r1, dst + 0);
            pack2(r2, r3, dst + 32);
        };

        const int us = static_cast<int>(b.stm);
        const int th = us ^ 1;
        accum_pack(bags.to[us], bags.cnt[us], act);
        accum_pack(bags.to[th], bags.cnt[th], act + NNUE_TH_H);

        const uint32_t* act32 = reinterpret_cast<const uint32_t*>(act);
        const int8_t* wbase = weights->W2_th_blk_q.ptr + size_t(ob) * NNUE_TH_CHUNKS * 128;
        const float* dq = weights->w2_th_dequant[ob];

#if defined(__AVX512BW__)
        const __m512i ones512 = _mm512_set1_epi16(1);
        auto dp_512 = [&](__m512i acc, __m512i u8, __m512i i8) -> __m512i {
#if defined(__AVX512VNNI__)
            (void)ones512;
            return _mm512_dpbusd_epi32(acc, u8, i8);
#else
            return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(u8, i8), ones512));
#endif
        };
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
        for (int c = 0; c < NNUE_TH_CHUNKS; c += 2) {
            __m512i in0 = _mm512_set1_epi32(static_cast<int>(act32[c]));
            __m512i in1 = _mm512_set1_epi32(static_cast<int>(act32[c + 1]));
            const int8_t* wp0 = wbase + size_t(c) * 128;
            const int8_t* wp1 = wp0 + 128;
            a0 = dp_512(a0, in0, _mm512_load_si512(reinterpret_cast<const __m512i*>(wp0)));
            a1 = dp_512(a1, in0, _mm512_load_si512(reinterpret_cast<const __m512i*>(wp0 + 64)));
            b0 = dp_512(b0, in1, _mm512_load_si512(reinterpret_cast<const __m512i*>(wp1)));
            b1 = dp_512(b1, in1, _mm512_load_si512(reinterpret_cast<const __m512i*>(wp1 + 64)));
        }
        a0 = _mm512_add_epi32(a0, b0);
        a1 = _mm512_add_epi32(a1, b1);
        _mm512_store_ps(out + 0,  _mm512_mul_ps(_mm512_cvtepi32_ps(a0), _mm512_load_ps(dq + 0)));
        _mm512_store_ps(out + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(a1), _mm512_load_ps(dq + 16)));
#else
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
#if defined(__AVXVNNI__)
        __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
        __m256i b2 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
        for (int c = 0; c < NNUE_TH_CHUNKS; c += 2) {
            __m256i in0 = _mm256_set1_epi32(static_cast<int>(act32[c]));
            __m256i in1 = _mm256_set1_epi32(static_cast<int>(act32[c + 1]));
            const __m256i* wp0 = reinterpret_cast<const __m256i*>(wbase + size_t(c) * 128);
            const __m256i* wp1 = wp0 + 4;
            a0 = _mm256_dpbusd_epi32(a0, in0, wp0[0]); a1 = _mm256_dpbusd_epi32(a1, in0, wp0[1]);
            a2 = _mm256_dpbusd_epi32(a2, in0, wp0[2]); a3 = _mm256_dpbusd_epi32(a3, in0, wp0[3]);
            b0 = _mm256_dpbusd_epi32(b0, in1, wp1[0]); b1 = _mm256_dpbusd_epi32(b1, in1, wp1[1]);
            b2 = _mm256_dpbusd_epi32(b2, in1, wp1[2]); b3 = _mm256_dpbusd_epi32(b3, in1, wp1[3]);
        }
        a0 = _mm256_add_epi32(a0, b0); a1 = _mm256_add_epi32(a1, b1);
        a2 = _mm256_add_epi32(a2, b2); a3 = _mm256_add_epi32(a3, b3);
#else
        const __m256i ones = _mm256_set1_epi16(1);
        for (int c = 0; c < NNUE_TH_CHUNKS; ++c) {
            __m256i in = _mm256_set1_epi32(static_cast<int>(act32[c]));
            const __m256i* wp = reinterpret_cast<const __m256i*>(wbase + size_t(c) * 128);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(in, wp[0]), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(in, wp[1]), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(in, wp[2]), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(in, wp[3]), ones));
        }
#endif
        _mm256_store_ps(out + 0,  _mm256_mul_ps(_mm256_cvtepi32_ps(a0), _mm256_load_ps(dq + 0)));
        _mm256_store_ps(out + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(a1), _mm256_load_ps(dq + 8)));
        _mm256_store_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(a2), _mm256_load_ps(dq + 16)));
        _mm256_store_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(a3), _mm256_load_ps(dq + 24)));
#endif
#endif // SKYFURY_NEON
    }

#if SKYFURY_NEON
    // ARM64 NEON implementation. The int8 activation range is [0, 127], so signed
    // SDOT is exact for the packed four-input blocks used by this network.
    float evaluate_logit_neon(const Board& b, float* out_att_us, float* out_att_them, float* out_draw_z) {
        const int H = weights->hidden;
        const int ob = (weights->n_out_buckets > 1)
            ? std::min(std::max(0, (popcount(b.occ) - 1) >> 2), weights->n_out_buckets - 1)
            : 0;
        const int16_t* raw_us = stack[top].acc[b.stm];
        const int16_t* raw_them = stack[top].acc[~b.stm];

        alignas(64) uint8_t act[2 * MAX_H]{};
        alignas(64) uint16_t nnz[(2 * MAX_H) / 4 + 16]{};
        int nnz_cnt = 0;
        constexpr int16_t round_bias = static_cast<int16_t>(1 << (NNUE_QA_SHIFT - 1));
        const int16x8_t zero_i16 = vdupq_n_s16(0);
        const int16x8_t qa_i16 = vdupq_n_s16(NNUE_QA);
        const int16x8_t round_i16 = vdupq_n_s16(round_bias);
        const int16x8_t screlu_round_i16 = vdupq_n_s16(NNUE_SC_ROUND);

        auto quantize = [&](const int16_t* src, uint8_t* dst, int chunk_off) {
            for (int base = 0; base < H; base += 32) {
                for (int j = 0; j < 32; j += 8) {
                    int16x8_t v = vminq_s16(vmaxq_s16(vld1q_s16(src + base + j), zero_i16), qa_i16);
                    v = vshrq_n_s16(vaddq_s16(v, round_i16), NNUE_QA_SHIFT);
                    if (weights->act_l1 == 1)
                        v = vshrq_n_s16(vaddq_s16(vmulq_s16(v, v), screlu_round_i16), NNUE_SC_SHIFT);
                    vst1_u8(dst + base + j, vmovn_u16(vreinterpretq_u16_s16(v)));
                }
                uint32_t mask = 0;
                for (int c = 0; c < 8; ++c) {
                    const int k = base + c * 4;
                    if ((dst[k] | dst[k + 1] | dst[k + 2] | dst[k + 3]) != 0)
                        mask |= 1u << c;
                }
                const uint8_t count = NNZ_TABLE.cnt[mask];
                for (uint8_t i = 0; i < count; ++i)
                    nnz[nnz_cnt++] = static_cast<uint16_t>(chunk_off + (base >> 2) + NNZ_TABLE.idx[mask][i]);
            }
        };
        quantize(raw_us, act, 0);
        quantize(raw_them, act + H, H >> 2);

        const int8_t* W2 = weights->W2_blk_q.ptr + size_t(ob) * weights->w2_bucket_stride;
        const float* w2_dq = weights->w2_dequant[ob];
        const float* b2 = weights->b2[ob];
        const float* W3 = weights->W3[ob];
        const float* b3 = weights->b3[ob];
        const float* W4 = weights->W4[ob];
        const float b4 = weights->b4[ob];

        int32x4_t acc[8];
        for (int g = 0; g < 8; ++g) acc[g] = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
        for (int k = 0; k < nnz_cnt; ++k) {
            const int idx = nnz[k];
            uint32_t packed;
            std::memcpy(&packed, act + idx * 4, sizeof(packed));
            const int8x16_t av = vreinterpretq_s8_u32(vdupq_n_u32(packed));
            const int8_t* block = W2 + size_t(idx) * 128;
            for (int g = 0; g < 8; ++g)
                acc[g] = vdotq_s32(acc[g], av, vld1q_s8(block + g * 16));
        }
#else
        alignas(16) int32_t sums[32]{};
        for (int k = 0; k < nnz_cnt; ++k) {
            const int idx = nnz[k];
            const int8_t* block = W2 + size_t(idx) * 128;
            for (int out = 0; out < 32; ++out) {
                int sum = sums[out];
                for (int r = 0; r < 4; ++r)
                    sum += int(act[idx * 4 + r]) * int(block[out * 4 + r]);
                sums[out] = sum;
            }
        }
        for (int g = 0; g < 8; ++g) acc[g] = vld1q_s32(sums + g * 4);
#endif

        alignas(16) float h1[32];
        float threat_delta[32];
        if (weights->has_threat) eval_threat_l2_delta(b, ob, threat_delta);
        const float32x4_t zero_f = vdupq_n_f32(0.0f);
        const float32x4_t one_f = vdupq_n_f32(1.0f);
        for (int g = 0; g < 8; ++g) {
            const int i = g * 4;
            float32x4_t f = vfmaq_f32(vld1q_f32(b2 + i), vcvtq_f32_s32(acc[g]), vld1q_f32(w2_dq + i));
            if (weights->has_threat) f = vaddq_f32(f, vld1q_f32(threat_delta + i));
            f = vminq_f32(vmaxq_f32(f, zero_f), one_f);
            if (weights->act_hidden == 1) f = vmulq_f32(f, f);
            vst1q_f32(h1 + i, f);
        }

        float32x4_t z[8];
        for (int g = 0; g < 8; ++g) z[g] = vld1q_f32(b3 + g * 4);
        for (int i = 0; i < 32; ++i) {
            if (h1[i] <= 0.0f) continue;
            const float* row = W3 + i * 32;
            for (int g = 0; g < 8; ++g)
                z[g] = vfmaq_n_f32(z[g], vld1q_f32(row + g * 4), h1[i]);
        }
        for (int g = 0; g < 8; ++g) {
            z[g] = vminq_f32(vmaxq_f32(z[g], zero_f), one_f);
            if (weights->act_hidden == 1) z[g] = vmulq_f32(z[g], z[g]);
        }

        auto dot_head = [&](const float* w) {
            float32x4_t sum = vdupq_n_f32(0.0f);
            for (int g = 0; g < 8; ++g)
                sum = vfmaq_f32(sum, z[g], vld1q_f32(w + g * 4));
            return vaddvq_f32(sum);
        };

        const float logit = dot_head(W4) + b4;
        if (out_att_us && out_att_them && weights->has_att_head) {
            *out_att_us = std::max(0.0f, dot_head(weights->W_att_us[ob]) + weights->b_att_us[ob]) * 1000.0f;
            *out_att_them = std::max(0.0f, dot_head(weights->W_att_them[ob]) + weights->b_att_them[ob]) * 1000.0f;
        }
        if (out_draw_z && weights->has_draw_head)
            *out_draw_z = dot_head(weights->W_draw[ob]) + weights->b_draw[ob];
        return logit;
    }
#endif

    // Quantized uint8 x int8 NNZ-sparse L1->L2 (Stockfish blocked-4 broadcast dpbusd, zero hadd!) + FMA L3->L4
    // v2 uses CReLU, v3 adds material buckets and SCReLU, and v4 adds threats before the L2 activation.
    float evaluate_logit(const Board& b, float* out_att_us = nullptr, float* out_att_them = nullptr,
                         float* out_draw_z = nullptr) {
        ensure_computed(WHITE, b);
        ensure_computed(BLACK, b);
#if SKYFURY_NEON
        return evaluate_logit_neon(b, out_att_us, out_att_them, out_draw_z);
#else
        const int H = weights->hidden;
        const int ob = (weights->n_out_buckets > 1)
            ? std::min(std::max(0, (popcount(b.occ) - 1) >> 2), weights->n_out_buckets - 1)
            : 0;
        const int16_t* raw_us   = stack[top].acc[b.stm];
        const int16_t* raw_them = stack[top].acc[~b.stm];

        // ClippedReLU / SCReLU [0, NNUE_QA] -> rounded uint8 [0, NNUE_QA_ACT] + branchless 4-byte NNZ chunk extraction
        alignas(64) uint8_t  act[2 * MAX_H];
        alignas(64) uint16_t nnz[(2 * MAX_H) / 4 + 16];
        int nnz_cnt = 0;
        constexpr int16_t ROUND_BIAS = static_cast<int16_t>(1 << (NNUE_QA_SHIFT - 1));

        auto push_nnz8 = [&](uint32_t mask8, int base_chunk) {
            __m128i offs = _mm_load_si128(reinterpret_cast<const __m128i*>(NNZ_TABLE.idx[mask8]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + nnz_cnt),
                             _mm_add_epi16(offs, _mm_set1_epi16(static_cast<int16_t>(base_chunk))));
            nnz_cnt += NNZ_TABLE.cnt[mask8];
        };

#if defined(__AVX512BW__)
        const __m512i z512     = _mm512_setzero_si512();
        const __m512i qa512    = _mm512_set1_epi16(NNUE_QA);
        const __m512i rnd512   = _mm512_set1_epi16(ROUND_BIAS);
        const __m512i scrnd512 = _mm512_set1_epi16(NNUE_SC_ROUND);
        const __m512i perm512  = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);

        auto quant_pack_512 = [&](auto use_screlu_tag, const int16_t* src, uint8_t* dst, int chunk_off) {
            constexpr bool USE_SCRELU = decltype(use_screlu_tag)::value;
            int i = 0;
            for (; i + 64 <= H; i += 64) {
                __m512i v0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const __m512i*>(src + i)), z512), qa512);
                __m512i v1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 32)), z512), qa512);
                v0 = _mm512_srli_epi16(_mm512_add_epi16(v0, rnd512), NNUE_QA_SHIFT);
                v1 = _mm512_srli_epi16(_mm512_add_epi16(v1, rnd512), NNUE_QA_SHIFT);
                if constexpr (USE_SCRELU) {
                    v0 = _mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(v0, v0), scrnd512), NNUE_SC_SHIFT);
                    v1 = _mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(v1, v1), scrnd512), NNUE_SC_SHIFT);
                }
                __m512i p = _mm512_packus_epi16(v0, v1);
                p = _mm512_permutexvar_epi64(perm512, p);
                // The second perspective starts at byte H, a multiple of 32.
                _mm512_storeu_si512(dst + i, p);
                uint32_t m16 = static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(p, z512));
                int c = chunk_off + (i >> 2);
                push_nnz8(m16 & 0xFFu, c);
                push_nnz8(m16 >> 8,    c + 8);
            }
            if (i + 32 <= H) {
                const __m256i z256 = _mm256_setzero_si256();
                const __m256i qa256 = _mm256_set1_epi16(NNUE_QA);
                const __m256i rnd256 = _mm256_set1_epi16(ROUND_BIAS);
                const __m256i scrnd256 = _mm256_set1_epi16(NNUE_SC_ROUND);
                __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), z256), qa256);
                __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), z256), qa256);
                v0 = _mm256_srli_epi16(_mm256_add_epi16(v0, rnd256), NNUE_QA_SHIFT);
                v1 = _mm256_srli_epi16(_mm256_add_epi16(v1, rnd256), NNUE_QA_SHIFT);
                if constexpr (USE_SCRELU) {
                    v0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(v0, v0), scrnd256), NNUE_SC_SHIFT);
                    v1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(v1, v1), scrnd256), NNUE_SC_SHIFT);
                }
                __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), p);
                uint32_t m8 = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, z256)))) & 0xFFu;
                push_nnz8(m8, chunk_off + (i >> 2));
            }
        };
        if (weights->act_l1 == 1) {
            quant_pack_512(std::true_type{},  raw_us,   act,     0);
            quant_pack_512(std::true_type{},  raw_them, act + H, H >> 2);
        } else {
            quant_pack_512(std::false_type{}, raw_us,   act,     0);
            quant_pack_512(std::false_type{}, raw_them, act + H, H >> 2);
        }
#else
        const __m256i z256     = _mm256_setzero_si256();
        const __m256i qa256    = _mm256_set1_epi16(NNUE_QA);
        const __m256i rnd256   = _mm256_set1_epi16(ROUND_BIAS);
        const __m256i scrnd256 = _mm256_set1_epi16(NNUE_SC_ROUND);

        auto quant_pack_256 = [&](auto use_screlu_tag, const int16_t* src, uint8_t* dst, int chunk_off) {
            constexpr bool USE_SCRELU = decltype(use_screlu_tag)::value;
            for (int i = 0; i < H; i += 32) {
                __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), z256), qa256);
                __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), z256), qa256);
                u0 = _mm256_srli_epi16(_mm256_add_epi16(u0, rnd256), NNUE_QA_SHIFT);
                u1 = _mm256_srli_epi16(_mm256_add_epi16(u1, rnd256), NNUE_QA_SHIFT);
                if constexpr (USE_SCRELU) {
                    u0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(u0, u0), scrnd256), NNUE_SC_SHIFT);
                    u1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(u1, u1), scrnd256), NNUE_SC_SHIFT);
                }
                __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(u0, u1), 0xD8);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), p);
                uint32_t m8 = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, z256)))) & 0xFFu;
                push_nnz8(m8, chunk_off + (i >> 2));
            }
        };
        if (weights->act_l1 == 1) {
            quant_pack_256(std::true_type{},  raw_us,   act,     0);
            quant_pack_256(std::true_type{},  raw_them, act + H, H >> 2);
        } else {
            quant_pack_256(std::false_type{}, raw_us,   act,     0);
            quant_pack_256(std::false_type{}, raw_them, act + H, H >> 2);
        }
#endif

        // Layer 2: (2H -> 32) sparse 4-byte broadcast dpbusd -> 32 int32 outputs directly (zero horizontal reductions!)
        alignas(64) float h1[32];
        const uint32_t* act32 = reinterpret_cast<const uint32_t*>(act);
        const int8_t* W2      = weights->W2_blk_q.ptr + size_t(ob) * weights->w2_bucket_stride;
        const float* w2_dq    = weights->w2_dequant[ob];
        const float* b2_p     = weights->b2[ob];
        const float* W3_p     = weights->W3[ob];
        const float* b3_p     = weights->b3[ob];
        const float* W4_p     = weights->W4[ob];
        const float  b4_v     = weights->b4[ob];

#if defined(__AVX512BW__)
        const __m512i ones512 = _mm512_set1_epi16(1);
        auto dp_512 = [&](__m512i acc, __m512i u8, __m512i i8) -> __m512i {
#if defined(__AVX512VNNI__)
            (void)ones512;
            return _mm512_dpbusd_epi32(acc, u8, i8);
#else
            return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(u8, i8), ones512));
#endif
        };

        __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
        __m512i acc4 = _mm512_setzero_si512(), acc5 = _mm512_setzero_si512();
        __m512i acc6 = _mm512_setzero_si512(), acc7 = _mm512_setzero_si512();
        int k = 0;
        for (; k + 3 < nnz_cnt; k += 4) {
            int i0 = nnz[k], i1 = nnz[k + 1], i2 = nnz[k + 2], i3 = nnz[k + 3];
            __m512i v0 = _mm512_set1_epi32(static_cast<int>(act32[i0]));
            __m512i v1 = _mm512_set1_epi32(static_cast<int>(act32[i1]));
            __m512i v2 = _mm512_set1_epi32(static_cast<int>(act32[i2]));
            __m512i v3 = _mm512_set1_epi32(static_cast<int>(act32[i3]));
            const int8_t* w0 = W2 + size_t(i0) * 128;
            const int8_t* w1 = W2 + size_t(i1) * 128;
            const int8_t* w2 = W2 + size_t(i2) * 128;
            const int8_t* w3 = W2 + size_t(i3) * 128;
            acc0 = dp_512(acc0, v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w0)));
            acc1 = dp_512(acc1, v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w0 + 64)));
            acc2 = dp_512(acc2, v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w1)));
            acc3 = dp_512(acc3, v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w1 + 64)));
            acc4 = dp_512(acc4, v2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w2)));
            acc5 = dp_512(acc5, v2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w2 + 64)));
            acc6 = dp_512(acc6, v3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w3)));
            acc7 = dp_512(acc7, v3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w3 + 64)));
        }
        acc0 = _mm512_add_epi32(_mm512_add_epi32(acc0, acc2), _mm512_add_epi32(acc4, acc6));
        acc1 = _mm512_add_epi32(_mm512_add_epi32(acc1, acc3), _mm512_add_epi32(acc5, acc7));
        for (; k < nnz_cnt; ++k) {
            int i0 = nnz[k];
            __m512i v0 = _mm512_set1_epi32(static_cast<int>(act32[i0]));
            const int8_t* w0 = W2 + size_t(i0) * 128;
            acc0 = dp_512(acc0, v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w0)));
            acc1 = dp_512(acc1, v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w0 + 64)));
        }

        const __m512 zero_f16 = _mm512_setzero_ps();
        const __m512 one_f16  = _mm512_set1_ps(1.0f);
        __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), _mm512_load_ps(w2_dq),      _mm512_load_ps(b2_p));
        __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), _mm512_load_ps(w2_dq + 16), _mm512_load_ps(b2_p + 16));
        if (weights->has_threat) {
            alignas(64) float th_d[32];
            eval_threat_l2_delta(b, ob, th_d);
            f0 = _mm512_add_ps(f0, _mm512_load_ps(th_d));
            f1 = _mm512_add_ps(f1, _mm512_load_ps(th_d + 16));
        }
        f0 = _mm512_min_ps(_mm512_max_ps(f0, zero_f16), one_f16);
        f1 = _mm512_min_ps(_mm512_max_ps(f1, zero_f16), one_f16);
        if (weights->act_hidden == 1) {
            f0 = _mm512_mul_ps(f0, f0);
            f1 = _mm512_mul_ps(f1, f1);
        }
        _mm512_store_ps(h1,      f0);
        _mm512_store_ps(h1 + 16, f1);
#else
        const __m256i ones_i16 = _mm256_set1_epi16(1);
        auto dp_256 = [&](__m256i acc, __m256i u8, __m256i i8) -> __m256i {
#if defined(__AVXVNNI__)
            (void)ones_i16;
            return _mm256_dpbusd_epi32(acc, u8, i8);
#else
            return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8, i8), ones_i16));
#endif
        };

        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
        __m256i acc4 = _mm256_setzero_si256(), acc5 = _mm256_setzero_si256();
        __m256i acc6 = _mm256_setzero_si256(), acc7 = _mm256_setzero_si256();
        int k = 0;
        for (; k + 1 < nnz_cnt; k += 2) {
            int idx0 = nnz[k];
            int idx1 = nnz[k + 1];
            __m256i v0 = _mm256_set1_epi32(static_cast<int>(act32[idx0]));
            __m256i v1 = _mm256_set1_epi32(static_cast<int>(act32[idx1]));
            const int8_t* w0 = W2 + size_t(idx0) * 128;
            const int8_t* w1 = W2 + size_t(idx1) * 128;
            acc0 = dp_256(acc0, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 0)));
            acc1 = dp_256(acc1, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 32)));
            acc2 = dp_256(acc2, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 64)));
            acc3 = dp_256(acc3, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 96)));
            acc4 = dp_256(acc4, v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 0)));
            acc5 = dp_256(acc5, v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 32)));
            acc6 = dp_256(acc6, v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 64)));
            acc7 = dp_256(acc7, v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 96)));
        }
        acc0 = _mm256_add_epi32(acc0, acc4);
        acc1 = _mm256_add_epi32(acc1, acc5);
        acc2 = _mm256_add_epi32(acc2, acc6);
        acc3 = _mm256_add_epi32(acc3, acc7);
        if (k < nnz_cnt) {
            int idx0 = nnz[k];
            __m256i v0 = _mm256_set1_epi32(static_cast<int>(act32[idx0]));
            const int8_t* w0 = W2 + size_t(idx0) * 128;
            acc0 = dp_256(acc0, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 0)));
            acc1 = dp_256(acc1, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 32)));
            acc2 = dp_256(acc2, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 64)));
            acc3 = dp_256(acc3, v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 96)));
        }

        const __m256 zero_f8 = _mm256_setzero_ps();
        const __m256 one_f8  = _mm256_set1_ps(1.0f);
        __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_load_ps(w2_dq + 0),  _mm256_load_ps(b2_p + 0));
        __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_load_ps(w2_dq + 8),  _mm256_load_ps(b2_p + 8));
        __m256 f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc2), _mm256_load_ps(w2_dq + 16), _mm256_load_ps(b2_p + 16));
        __m256 f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc3), _mm256_load_ps(w2_dq + 24), _mm256_load_ps(b2_p + 24));
        if (weights->has_threat) {
            alignas(64) float th_d[32];
            eval_threat_l2_delta(b, ob, th_d);
            f0 = _mm256_add_ps(f0, _mm256_load_ps(th_d + 0));
            f1 = _mm256_add_ps(f1, _mm256_load_ps(th_d + 8));
            f2 = _mm256_add_ps(f2, _mm256_load_ps(th_d + 16));
            f3 = _mm256_add_ps(f3, _mm256_load_ps(th_d + 24));
        }
        f0 = _mm256_min_ps(_mm256_max_ps(f0, zero_f8), one_f8);
        f1 = _mm256_min_ps(_mm256_max_ps(f1, zero_f8), one_f8);
        f2 = _mm256_min_ps(_mm256_max_ps(f2, zero_f8), one_f8);
        f3 = _mm256_min_ps(_mm256_max_ps(f3, zero_f8), one_f8);
        if (weights->act_hidden == 1) {
            f0 = _mm256_mul_ps(f0, f0);
            f1 = _mm256_mul_ps(f1, f1);
            f2 = _mm256_mul_ps(f2, f2);
            f3 = _mm256_mul_ps(f3, f3);
        }
        _mm256_store_ps(h1 + 0,  f0);
        _mm256_store_ps(h1 + 8,  f1);
        _mm256_store_ps(h1 + 16, f2);
        _mm256_store_ps(h1 + 24, f3);
#endif

        // Layer 3: (32 -> 32)
#if defined(__AVX512F__)
        __m512 zt0 = _mm512_load_ps(b3_p + 0);
        __m512 zt1 = _mm512_load_ps(b3_p + 16);
        for (int i = 0; i < 32; ++i) {
            if (h1[i] <= 0.0f) continue;
            __m512 x = _mm512_set1_ps(h1[i]);
            const float* row = W3_p + i * 32;
            zt0 = _mm512_fmadd_ps(x, _mm512_load_ps(row + 0),  zt0);
            zt1 = _mm512_fmadd_ps(x, _mm512_load_ps(row + 16), zt1);
        }
        zt0 = _mm512_min_ps(_mm512_max_ps(zt0, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
        zt1 = _mm512_min_ps(_mm512_max_ps(zt1, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
        if (weights->act_hidden == 1) {
            zt0 = _mm512_mul_ps(zt0, zt0);
            zt1 = _mm512_mul_ps(zt1, zt1);
        }
        __m512 zd = _mm512_fmadd_ps(zt1, _mm512_load_ps(W4_p + 16),
                                    _mm512_mul_ps(zt0, _mm512_load_ps(W4_p + 0)));
        float logit = _mm512_reduce_add_ps(zd) + b4_v;

        if (out_att_us && out_att_them && weights->has_att_head) {
            __m512 zau = _mm512_fmadd_ps(zt1, _mm512_load_ps(weights->W_att_us[ob] + 16),
                                         _mm512_mul_ps(zt0, _mm512_load_ps(weights->W_att_us[ob] + 0)));
            __m512 zat = _mm512_fmadd_ps(zt1, _mm512_load_ps(weights->W_att_them[ob] + 16),
                                         _mm512_mul_ps(zt0, _mm512_load_ps(weights->W_att_them[ob] + 0)));
            *out_att_us   = std::max(0.0f, _mm512_reduce_add_ps(zau) + weights->b_att_us[ob]) * 1000.0f;
            *out_att_them = std::max(0.0f, _mm512_reduce_add_ps(zat) + weights->b_att_them[ob]) * 1000.0f;
        }
        if (out_draw_z && weights->has_draw_head) {
            __m512 zdr = _mm512_fmadd_ps(zt1, _mm512_load_ps(weights->W_draw[ob] + 16),
                                         _mm512_mul_ps(zt0, _mm512_load_ps(weights->W_draw[ob] + 0)));
            *out_draw_z = _mm512_reduce_add_ps(zdr) + weights->b_draw[ob];
        }
        return logit;
#else
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        __m256 t0 = _mm256_load_ps(b3_p + 0);
        __m256 t1 = _mm256_load_ps(b3_p + 8);
        __m256 t2 = _mm256_load_ps(b3_p + 16);
        __m256 t3 = _mm256_load_ps(b3_p + 24);
        for (int i = 0; i < 32; ++i) {
            if (h1[i] <= 0.0f) continue;
            __m256 x = _mm256_broadcast_ss(h1 + i);
            const float* row = W3_p + i * 32;
            t0 = _mm256_fmadd_ps(x, _mm256_load_ps(row + 0),  t0);
            t1 = _mm256_fmadd_ps(x, _mm256_load_ps(row + 8),  t1);
            t2 = _mm256_fmadd_ps(x, _mm256_load_ps(row + 16), t2);
            t3 = _mm256_fmadd_ps(x, _mm256_load_ps(row + 24), t3);
        }
        t0 = _mm256_min_ps(_mm256_max_ps(t0, zero), one);
        t1 = _mm256_min_ps(_mm256_max_ps(t1, zero), one);
        t2 = _mm256_min_ps(_mm256_max_ps(t2, zero), one);
        t3 = _mm256_min_ps(_mm256_max_ps(t3, zero), one);
        if (weights->act_hidden == 1) {
            t0 = _mm256_mul_ps(t0, t0);
            t1 = _mm256_mul_ps(t1, t1);
            t2 = _mm256_mul_ps(t2, t2);
            t3 = _mm256_mul_ps(t3, t3);
        }

        // Layer 4: (32 -> 1)
        auto hsum256 = [](__m256 v) -> float {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 sum = _mm_add_ps(lo, hi);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            return _mm_cvtss_f32(sum);
        };

        __m256 d = _mm256_mul_ps(t0, _mm256_load_ps(W4_p + 0));
        d = _mm256_fmadd_ps(t1, _mm256_load_ps(W4_p + 8),  d);
        d = _mm256_fmadd_ps(t2, _mm256_load_ps(W4_p + 16), d);
        d = _mm256_fmadd_ps(t3, _mm256_load_ps(W4_p + 24), d);
        float logit = hsum256(d) + b4_v;

        if (out_att_us && out_att_them && weights->has_att_head) {
            __m256 au = _mm256_mul_ps(t0, _mm256_load_ps(weights->W_att_us[ob] + 0));
            au = _mm256_fmadd_ps(t1, _mm256_load_ps(weights->W_att_us[ob] + 8),  au);
            au = _mm256_fmadd_ps(t2, _mm256_load_ps(weights->W_att_us[ob] + 16), au);
            au = _mm256_fmadd_ps(t3, _mm256_load_ps(weights->W_att_us[ob] + 24), au);

            __m256 at = _mm256_mul_ps(t0, _mm256_load_ps(weights->W_att_them[ob] + 0));
            at = _mm256_fmadd_ps(t1, _mm256_load_ps(weights->W_att_them[ob] + 8),  at);
            at = _mm256_fmadd_ps(t2, _mm256_load_ps(weights->W_att_them[ob] + 16), at);
            at = _mm256_fmadd_ps(t3, _mm256_load_ps(weights->W_att_them[ob] + 24), at);

            *out_att_us   = std::max(0.0f, hsum256(au) + weights->b_att_us[ob]) * 1000.0f;
            *out_att_them = std::max(0.0f, hsum256(at) + weights->b_att_them[ob]) * 1000.0f;
        }
        if (out_draw_z && weights->has_draw_head) {
            __m256 dz = _mm256_mul_ps(t0, _mm256_load_ps(weights->W_draw[ob] + 0));
            dz = _mm256_fmadd_ps(t1, _mm256_load_ps(weights->W_draw[ob] + 8),  dz);
            dz = _mm256_fmadd_ps(t2, _mm256_load_ps(weights->W_draw[ob] + 16), dz);
            dz = _mm256_fmadd_ps(t3, _mm256_load_ps(weights->W_draw[ob] + 24), dz);
            *out_draw_z = hsum256(dz) + weights->b_draw[ob];
        }
        return logit;
#endif
#endif // SKYFURY_NEON
    }
};

} // namespace skyfury
