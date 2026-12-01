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
#include <cstdlib>

namespace skyfury {

namespace attacks {

inline Bitboard KNIGHT_ATTACKS[64];
inline Bitboard KING_ATTACKS[64];
inline Bitboard PAWN_ATTACKS[2][64];
inline Bitboard PASSED_MASK[2][64];
inline int TROP7[64][64];

// Line geometry:
// CHECK_RAY_BB[ksq][checker] = squares strictly between ksq and checker, OR'd with (1ULL << checker)
// PIN_LINE_BB[s1][s2]        = entire rank/file/diagonal passing through s1 and s2 (0 if not aligned)
inline Bitboard CHECK_RAY_BB[64][64];
inline Bitboard PIN_LINE_BB[64][64];

// PEXT slider tables
inline Bitboard ROOK_MASK[64];
inline Bitboard BISHOP_MASK[64];
inline Bitboard ROOK_PSEUDO[64];
inline Bitboard BISHOP_PSEUDO[64];
inline uint32_t ROOK_OFFSET[64];
inline uint32_t BISHOP_OFFSET[64];
inline Bitboard ROOK_TABLE[102400];
inline Bitboard BISHOP_TABLE[5248];

// Software PEXT/PDEP fallbacks: the loops follow the Chess Programming Wiki's BMI2 page
// (https://www.chessprogramming.org/BMI2), which credits the PEXT routine to Gerd Isenberg and the PDEP routine to
// Ronald de Man.
inline uint64_t pext_u64(uint64_t val, uint64_t mask) {
#if defined(__BMI2__)
    return _pext_u64(val, mask);
#else
    uint64_t res = 0;
    for (uint64_t bb = 1; mask; bb += bb) {
        if (val & mask & -mask) res |= bb;
        mask &= mask - 1;
    }
    return res;
#endif
}

inline uint64_t pdep_u64_sw(uint64_t val, uint64_t mask) {
    uint64_t res = 0;
    for (uint64_t bb = 1; mask; bb += bb) {
        if (val & bb) res |= (mask & -mask);
        mask &= mask - 1;
    }
    return res;
}

inline Bitboard sliding_slow(int sq, Bitboard occ, const int df[4], const int dr[4]) {
    Bitboard att = 0;
    int f0 = sq & 7, r0 = sq >> 3;
    for (int d = 0; d < 4; ++d) {
        int f = f0 + df[d], r = r0 + dr[d];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int s = (r << 3) | f;
            att |= sq_bb(s);
            if (occ & sq_bb(s)) break;
            f += df[d];
            r += dr[d];
        }
    }
    return att;
}

inline void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    const int k_df[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int k_dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int n_df[8] = {-2, -1, 1, 2, -2, -1, 1, 2};
    const int n_dr[8] = {-1, -2, -2, -1, 1, 2, 2, 1};

    for (int sq = 0; sq < 64; ++sq) {
        int f = sq & 7, r = sq >> 3;
        Bitboard ka = 0, na = 0;
        for (int i = 0; i < 8; ++i) {
            int kf = f + k_df[i], kr = r + k_dr[i];
            if (kf >= 0 && kf < 8 && kr >= 0 && kr < 8) ka |= sq_bb((kr << 3) | kf);
            int nf = f + n_df[i], nr = r + n_dr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) na |= sq_bb((nr << 3) | nf);
        }
        KING_ATTACKS[sq] = ka;
        KNIGHT_ATTACKS[sq] = na;
        PAWN_ATTACKS[WHITE][sq] = pawn_attacks_bb(sq_bb(sq), WHITE);
        PAWN_ATTACKS[BLACK][sq] = pawn_attacks_bb(sq_bb(sq), BLACK);

        // Passed pawn masks & tropism matching the original Python prototype
        Bitboard pm_w = 0, pm_b = 0;
        for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ++ff) {
            for (int rr = 0; rr < 8; ++rr) {
                Bitboard bit = sq_bb((rr << 3) | ff);
                if (rr > r) pm_w |= bit;
                if (rr < r) pm_b |= bit;
            }
        }
        PASSED_MASK[WHITE][sq] = pm_w;
        PASSED_MASK[BLACK][sq] = pm_b;

        for (int s2 = 0; s2 < 64; ++s2) {
            int df = std::abs((s2 & 7) - f);
            int dr = std::abs((s2 >> 3) - r);
            TROP7[sq][s2] = 7 - std::max(df, dr);
        }
    }

    // Initialize PEXT Rook and Bishop tables
    const int r_df[4] = {1, -1, 0, 0};
    const int r_dr[4] = {0, 0, 1, -1};
    const int b_df[4] = {1, -1, 1, -1};
    const int b_dr[4] = {1, 1, -1, -1};

    uint32_t r_off = 0, b_off = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int f = sq & 7, r = sq >> 3;
        Bitboard edges = ((RANK_1_BB | RANK_8_BB) & ~RANK_BB[r]) |
                         ((FILE_A_BB | FILE_H_BB) & ~FILE_BB[f]);

        Bitboard rpseudo = sliding_slow(sq, 0, r_df, r_dr);
        ROOK_PSEUDO[sq] = rpseudo;
        Bitboard rmask = rpseudo & ~edges;
        ROOK_MASK[sq] = rmask;
        ROOK_OFFSET[sq] = r_off;
        uint32_t r_cnt = 1U << popcount(rmask);
        for (uint32_t idx = 0; idx < r_cnt; ++idx) {
            Bitboard occ = pdep_u64_sw(idx, rmask);
            ROOK_TABLE[r_off + idx] = sliding_slow(sq, occ, r_df, r_dr);
        }
        r_off += r_cnt;

        Bitboard bpseudo = sliding_slow(sq, 0, b_df, b_dr);
        BISHOP_PSEUDO[sq] = bpseudo;
        Bitboard bmask = bpseudo & ~edges;
        BISHOP_MASK[sq] = bmask;
        BISHOP_OFFSET[sq] = b_off;
        uint32_t b_cnt = 1U << popcount(bmask);
        for (uint32_t idx = 0; idx < b_cnt; ++idx) {
            Bitboard occ = pdep_u64_sw(idx, bmask);
            BISHOP_TABLE[b_off + idx] = sliding_slow(sq, occ, b_df, b_dr);
        }
        b_off += b_cnt;
    }

    // Initialize line/ray tables
    for (int s1 = 0; s1 < 64; ++s1) {
        for (int s2 = 0; s2 < 64; ++s2) {
            CHECK_RAY_BB[s1][s2] = sq_bb(s2);
            PIN_LINE_BB[s1][s2] = 0;
            if (s1 == s2) continue;
            int f1 = s1 & 7, r1 = s1 >> 3;
            int f2 = s2 & 7, r2 = s2 >> 3;
            int df = f2 - f1, dr = r2 - r1;
            if (df == 0 || dr == 0 || std::abs(df) == std::abs(dr)) {
                int sf = (df > 0) ? 1 : (df < 0 ? -1 : 0);
                int sr = (dr > 0) ? 1 : (dr < 0 ? -1 : 0);
                // Strictly between + s2
                int cf = f1 + sf, cr = r1 + sr;
                Bitboard ray = 0;
                while (cf != f2 || cr != r2) {
                    ray |= sq_bb((cr << 3) | cf);
                    cf += sf;
                    cr += sr;
                }
                CHECK_RAY_BB[s1][s2] = ray | sq_bb(s2);

                // Full line across board
                Bitboard line = 0;
                cf = f1; cr = r1;
                while (cf >= 0 && cf < 8 && cr >= 0 && cr < 8) {
                    line |= sq_bb((cr << 3) | cf);
                    cf += sf; cr += sr;
                }
                cf = f1 - sf; cr = r1 - sr;
                while (cf >= 0 && cf < 8 && cr >= 0 && cr < 8) {
                    line |= sq_bb((cr << 3) | cf);
                    cf -= sf; cr -= sr;
                }
                PIN_LINE_BB[s1][s2] = line;
            }
        }
    }
}

inline Bitboard rook_attacks(int sq, Bitboard occ) {
    return ROOK_TABLE[ROOK_OFFSET[sq] + pext_u64(occ, ROOK_MASK[sq])];
}

inline Bitboard bishop_attacks(int sq, Bitboard occ) {
    return BISHOP_TABLE[BISHOP_OFFSET[sq] + pext_u64(occ, BISHOP_MASK[sq])];
}

inline Bitboard queen_attacks(int sq, Bitboard occ) {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

} // namespace attacks

} // namespace skyfury
