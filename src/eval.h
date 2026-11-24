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
#include "attacks.h"
#include "board.h"
#include "nnue.h"

namespace skyfury {

namespace eval_tables {

// Piece values (PIECE_VAL in types.h) and piece-square tables (rank 8 first, from White's point of view) are
// Tomasz Michniewski's "Simplified Evaluation Function", used unchanged:
// https://www.chessprogramming.org/Simplified_Evaluation_Function
// This hand-written evaluation is the fallback (EvalFile none) and labelled the first training rounds.
constexpr int PST_P[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0
};

constexpr int PST_N[64] = {
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
};

constexpr int PST_B[64] = {
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20
};

constexpr int PST_R[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0
};

constexpr int PST_Q[64] = {
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20
};

constexpr int PST_K_MG[64] = {
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20
};

constexpr int PST_K_EG[64] = {
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50
};

constexpr double ATT_MULT[8] = {0.0, 0.5, 1.2, 2.0, 2.6, 3.0, 3.2, 3.3};
constexpr int PASSED_BONUS[8] = {0, 5, 10, 20, 35, 60, 100, 0};

} // namespace eval_tables

// Fast king-attack computation for color 'c' (scaled by mg), used for NNUE personality overlay fallback
inline double compute_king_attack_only(const Board& b, Color c, double mg) {
    using namespace eval_tables;
    if (mg <= 0.0) return 0.0;
    Color opp = ~c;
    Bitboard occ = b.occ;
    Bitboard own_occ = b.by_color[c];
    int eksq = b.king_sq[opp];
    Bitboard pawns = b.pieces(PAWN, c);
    Bitboard epawns = b.pieces(PAWN, opp);
    const int* trop_t = attacks::TROP7[eksq];
    Bitboard zone = attacks::KING_ATTACKS[eksq] | sq_bb(eksq);

    int units = 0, attackers = 0, trop = 0;

    Bitboard bb = b.pieces(KNIGHT, c);
    while (bb) {
        int sq = pop_lsb(bb);
        Bitboard hit = attacks::KNIGHT_ATTACKS[sq] & zone;
        if (hit) { ++attackers; units += 2 * popcount(hit); }
        trop += 2 * trop_t[sq];
    }
    bb = b.pieces(BISHOP, c);
    while (bb) {
        int sq = pop_lsb(bb);
        Bitboard hit = attacks::bishop_attacks(sq, occ) & zone;
        if (hit) { ++attackers; units += 2 * popcount(hit); }
        trop += trop_t[sq];
    }
    bb = b.pieces(ROOK, c);
    while (bb) {
        int sq = pop_lsb(bb);
        Bitboard hit = attacks::rook_attacks(sq, occ) & zone;
        if (hit) { ++attackers; units += 3 * popcount(hit); }
        trop += 2 * trop_t[sq];
    }
    bb = b.pieces(QUEEN, c);
    while (bb) {
        int sq = pop_lsb(bb);
        Bitboard hit = attacks::queen_attacks(sq, occ) & zone;
        if (hit) { ++attackers; units += 5 * popcount(hit); }
        trop += 3 * trop_t[sq];
    }

    units += popcount(pawn_attacks_bb(pawns, c) & zone);
    double a = std::min(units * units * ATT_MULT[std::min(attackers, 7)] / 4.0, 1500.0);

    Bitboard heavy = (b.by_type[ROOK] | b.by_type[QUEEN]) & own_occ;
    int f = eksq & 7;
    for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ++ff) {
        Bitboard fm = FILE_BB[ff];
        if (!(epawns & fm)) {
            a += 15;
            if (!(pawns & fm)) a += 10;
            if (heavy & fm) a += 20;
        }
        Bitboard pb = pawns & fm;
        while (pb) {
            int sq = pop_lsb(pb);
            a += 4 * ((c == WHITE) ? ((sq >> 3) - 1) : (6 - (sq >> 3)));
        }
    }
    a += trop;
    return a * mg;
}

// Bit-exact port of Engine.evaluate() in the original Python prototype (same IEEE-754 double addition order, no FMA contraction)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
inline int evaluate_hand(const Board& b, const Personality& pers, Color eng) {
    using namespace eval_tables;

    Bitboard occ = b.occ;
    Bitboard pawns_all = b.by_type[PAWN];
    Bitboard knights   = b.by_type[KNIGHT];
    Bitboard bishops   = b.by_type[BISHOP];
    Bitboard rooks     = b.by_type[ROOK];
    Bitboard queens    = b.by_type[QUEEN];

    int npm = popcount(knights) + popcount(bishops) + 2 * popcount(rooks) + 4 * popcount(queens);
    double mg = std::min(npm, 24) / 24.0;
    double eg = 1.0 - mg;
    double passed_w = 0.5 + eg;

    double total[2]{0.0, 0.0};
    double attack[2]{0.0, 0.0};

    for (int ci = 0; ci < 2; ++ci) {
        Color c = (ci == 0) ? WHITE : BLACK;
        Color opp_c = ~c;
        bool mine = (c == eng);
        Bitboard own_occ = b.by_color[c];
        Bitboard not_own = ~own_occ;
        int eksq = b.king_sq[opp_c];
        int flip = (c == WHITE) ? 56 : 0;
        Bitboard pawns = pawns_all & own_occ;
        Bitboard epawns = pawns_all & b.by_color[opp_c];
        const int* trop_t = attacks::TROP7[eksq];
        double s = 0.0;

        // pawns + passed pawns
        int pv = mine ? pers.own_pawn : 100;
        const Bitboard* passed = attacks::PASSED_MASK[c];
        Bitboard bb = pawns;
        while (bb) {
            int sq = pop_lsb(bb);
            s += pv + PST_P[sq ^ flip];
            if (!(passed[sq] & epawns)) {
                int r_idx = (c == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
                s += PASSED_BONUS[r_idx] * passed_w;
            }
        }

        // pieces: material, placement, mobility, king attack
        Bitboard zone = attacks::KING_ATTACKS[eksq] | sq_bb(eksq);
        int units = 0, attackers = 0, trop = 0, mob = 0;

        // knights
        bb = knights & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[KNIGHT] + PST_N[sq ^ flip];
            Bitboard att = attacks::KNIGHT_ATTACKS[sq];
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) {
                attackers += 1;
                units += 2 * popcount(hit);
            }
            trop += 2 * trop_t[sq];
        }

        // bishops
        bb = bishops & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[BISHOP] + PST_B[sq ^ flip];
            Bitboard att = attacks::bishop_attacks(sq, occ);
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) {
                attackers += 1;
                units += 2 * popcount(hit);
            }
            trop += trop_t[sq];
        }

        // rooks
        bb = rooks & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[ROOK] + PST_R[sq ^ flip];
            Bitboard att = attacks::rook_attacks(sq, occ);
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) {
                attackers += 1;
                units += 3 * popcount(hit);
            }
            trop += 2 * trop_t[sq];
        }

        // queens
        int qv = mine ? pers.own_queen : PIECE_VAL[QUEEN];
        bb = queens & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += qv + PST_Q[sq ^ flip];
            Bitboard att = attacks::queen_attacks(sq, occ);
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) {
                attackers += 1;
                units += 5 * popcount(hit);
            }
            trop += 3 * trop_t[sq];
        }

        if (popcount(bishops & own_occ) >= 2) {
            s += 30;
        }
        units += popcount(pawn_attacks_bb(pawns, c) & zone);

        int ksq = b.king_sq[c];
        s += PST_K_MG[ksq ^ flip] * mg + PST_K_EG[ksq ^ flip] * eg;
        s += 3 * mob;

        // attack on the enemy king
        double a = std::min(units * units * ATT_MULT[std::min(attackers, 7)] / 4.0, 1500.0);
        Bitboard heavy = (rooks | queens) & own_occ;
        int f = eksq & 7;
        for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ++ff) {
            Bitboard fm = FILE_BB[ff];
            if (!(epawns & fm)) {
                a += 15;
                if (!(pawns & fm)) a += 10;
                if (heavy & fm) a += 20;
            }
            Bitboard pb = pawns & fm;
            while (pb) {
                int sq = pop_lsb(pb);
                a += 4 * ((c == WHITE) ? ((sq >> 3) - 1) : (6 - (sq >> 3)));
            }
        }
        a += trop;
        attack[c] = a * mg;
        total[c] = s;
    }

    Color opp = ~eng;
    double score = total[eng] - total[opp]
                 + attack[eng] * pers.aggression
                 - attack[opp] * pers.caution;
    double stm_score = (b.stm == eng) ? score : -score;
    return static_cast<int>(stm_score) + 10; // +10 tempo
}

// Symmetric, strictly zero-sum static evaluation (stm perspective, NO +10 tempo bias!)
// Uses balanced attack weight 1.35 = (2.0 + 0.7) / 2, pawn = 100, queen = 900.
// Guarantees: evaluate_symmetric(pos, White) == -evaluate_symmetric(pos, Black).
inline int evaluate_symmetric(const Board& b, double* out_att_stm = nullptr, double* out_att_opp = nullptr) {
    using namespace eval_tables;

    Bitboard occ = b.occ;
    Bitboard pawns_all = b.by_type[PAWN];
    Bitboard knights   = b.by_type[KNIGHT];
    Bitboard bishops   = b.by_type[BISHOP];
    Bitboard rooks     = b.by_type[ROOK];
    Bitboard queens    = b.by_type[QUEEN];

    int npm = popcount(knights) + popcount(bishops) + 2 * popcount(rooks) + 4 * popcount(queens);
    double mg = std::min(npm, 24) / 24.0;
    double eg = 1.0 - mg;
    double passed_w = 0.5 + eg;

    double total[2]{0.0, 0.0};
    double attack[2]{0.0, 0.0};

    for (int ci = 0; ci < 2; ++ci) {
        Color c = (ci == 0) ? WHITE : BLACK;
        Color opp_c = ~c;
        Bitboard own_occ = b.by_color[c];
        Bitboard not_own = ~own_occ;
        int eksq = b.king_sq[opp_c];
        int flip = (c == WHITE) ? 56 : 0;
        Bitboard pawns = pawns_all & own_occ;
        Bitboard epawns = pawns_all & b.by_color[opp_c];
        const int* trop_t = attacks::TROP7[eksq];
        double s = 0.0;

        const Bitboard* passed = attacks::PASSED_MASK[c];
        Bitboard bb = pawns;
        while (bb) {
            int sq = pop_lsb(bb);
            s += 100 + PST_P[sq ^ flip];
            if (!(passed[sq] & epawns)) {
                int r_idx = (c == WHITE) ? (sq >> 3) : (7 - (sq >> 3));
                s += PASSED_BONUS[r_idx] * passed_w;
            }
        }

        Bitboard zone = attacks::KING_ATTACKS[eksq] | sq_bb(eksq);
        int units = 0, attackers = 0, trop = 0, mob = 0;

        bb = knights & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[KNIGHT] + PST_N[sq ^ flip];
            Bitboard att = attacks::KNIGHT_ATTACKS[sq];
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) { ++attackers; units += 2 * popcount(hit); }
            trop += 2 * trop_t[sq];
        }
        bb = bishops & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[BISHOP] + PST_B[sq ^ flip];
            Bitboard att = attacks::bishop_attacks(sq, occ);
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) { ++attackers; units += 2 * popcount(hit); }
            trop += trop_t[sq];
        }
        bb = rooks & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[ROOK] + PST_R[sq ^ flip];
            Bitboard att = attacks::rook_attacks(sq, occ);
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) { ++attackers; units += 3 * popcount(hit); }
            trop += 2 * trop_t[sq];
        }
        bb = queens & own_occ;
        while (bb) {
            int sq = pop_lsb(bb);
            s += PIECE_VAL[QUEEN] + PST_Q[sq ^ flip];
            Bitboard att = attacks::queen_attacks(sq, occ);
            mob += popcount(att & not_own);
            Bitboard hit = att & zone;
            if (hit) { ++attackers; units += 5 * popcount(hit); }
            trop += 3 * trop_t[sq];
        }

        if (popcount(bishops & own_occ) >= 2) s += 30;
        units += popcount(pawn_attacks_bb(pawns, c) & zone);
        int ksq = b.king_sq[c];
        s += PST_K_MG[ksq ^ flip] * mg + PST_K_EG[ksq ^ flip] * eg;
        s += 3 * mob;

        double a = std::min(units * units * ATT_MULT[std::min(attackers, 7)] / 4.0, 1500.0);
        Bitboard heavy = (rooks | queens) & own_occ;
        int f = eksq & 7;
        for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ++ff) {
            Bitboard fm = FILE_BB[ff];
            if (!(epawns & fm)) {
                a += 15;
                if (!(pawns & fm)) a += 10;
                if (heavy & fm) a += 20;
            }
            Bitboard pb = pawns & fm;
            while (pb) {
                int sq = pop_lsb(pb);
                a += 4 * ((c == WHITE) ? ((sq >> 3) - 1) : (6 - (sq >> 3)));
            }
        }
        a += trop;
        attack[c] = a * mg;
        total[c] = s;
    }

    constexpr double SYM_ATT_WEIGHT = 1.35;
    Color stm = b.stm, opp = ~stm;
    if (out_att_stm) *out_att_stm = attack[stm];
    if (out_att_opp) *out_att_opp = attack[opp];

    double score = (total[stm] - total[opp]) + SYM_ATT_WEIGHT * (attack[stm] - attack[opp]);
    return static_cast<int>(score);
}

inline int material_balance(const Board& b, Color c) {
    Color opp = ~c;
    int m = 0;
    for (int pt = PAWN; pt <= QUEEN; ++pt) {
        m += PIECE_VAL[pt] * (popcount(b.pieces(static_cast<PieceType>(pt), c)) -
                              popcount(b.pieces(static_cast<PieceType>(pt), opp)));
    }
    return m;
}

} // namespace skyfury
