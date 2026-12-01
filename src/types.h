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

#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(_MSC_VER)
#include <intrin.h>
#elif !defined(__aarch64__) && (defined(__i386__) || defined(__x86_64__))
#include <x86intrin.h>
#endif

namespace skyfury {

using Bitboard = uint64_t;
using Move = uint16_t;

constexpr int INF_SCORE = 1000000000;
constexpr int MATE_SCORE = 100000;
constexpr int MATE_BOUND = MATE_SCORE - 1000;
constexpr int MAX_PLY = 128;
constexpr int MAX_GAME_PLY = 1024;

enum Color : int {
    WHITE = 0,
    BLACK = 1,
    NO_COLOR = 2
};

inline constexpr Color operator~(Color c) {
    return Color(c ^ 1);
}

enum PieceType : int {
    NO_PIECE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6
};

constexpr int PIECE_VAL[7] = {0, 100, 320, 330, 500, 900, 0};

enum CastlingRights : uint8_t {
    NO_CASTLING = 0,
    WK_CASTLE = 1,
    WQ_CASTLE = 2,
    BK_CASTLE = 4,
    BQ_CASTLE = 8,
    ALL_CASTLING = 15
};

// Move encoding (16-bit):
// bits 0..5:   from square (0..63)
// bits 6..11:  to square   (0..63)
// bits 12..15: flags
enum MoveFlag : uint16_t {
    MF_QUIET       = 0,
    MF_DOUBLE_PUSH = 1,
    MF_KING_CASTLE = 2,
    MF_QUEEN_CASTLE= 3,
    MF_CAPTURE     = 4,
    MF_EP_CAPTURE  = 5,
    MF_PROMO_N     = 8,
    MF_PROMO_B     = 9,
    MF_PROMO_R     = 10,
    MF_PROMO_Q     = 11,
    MF_CPROMO_N    = 12,
    MF_CPROMO_B    = 13,
    MF_CPROMO_R    = 14,
    MF_CPROMO_Q    = 15
};

constexpr Move MOVE_NONE = 0;

inline constexpr Move make_move_code(int from, int to, uint16_t flags = MF_QUIET) {
    return static_cast<Move>((from & 63) | ((to & 63) << 6) | (flags << 12));
}

inline constexpr int move_from(Move m) { return m & 63; }
inline constexpr int move_to(Move m) { return (m >> 6) & 63; }
inline constexpr uint16_t move_flags(Move m) { return m >> 12; }

inline constexpr bool move_is_capture(Move m) {
    uint16_t f = move_flags(m);
    return (f == MF_CAPTURE) || (f == MF_EP_CAPTURE) || (f >= MF_CPROMO_N);
}

inline constexpr bool move_is_ep(Move m) {
    return move_flags(m) == MF_EP_CAPTURE;
}

inline constexpr bool move_is_castling(Move m) {
    uint16_t f = move_flags(m);
    return f == MF_KING_CASTLE || f == MF_QUEEN_CASTLE;
}

inline constexpr bool move_is_promo(Move m) {
    return (move_flags(m) & 8) != 0;
}

inline constexpr PieceType move_promo_piece(Move m) {
    if (!move_is_promo(m)) return NO_PIECE;
    return static_cast<PieceType>(KNIGHT + (move_flags(m) & 3));
}

// Fast bitboard operations
inline constexpr Bitboard sq_bb(int sq) { return 1ULL << sq; }

inline int popcount(Bitboard b) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(b));
#else
    return __builtin_popcountll(b);
#endif
}

inline int ctzll(Bitboard b) {
#if defined(_MSC_VER)
    unsigned long idx;
    _BitScanForward64(&idx, b);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(b);
#endif
}

inline int pop_lsb(Bitboard& b) {
    int s = ctzll(b);
    b &= b - 1;
    return s;
}

constexpr Bitboard FILE_A_BB = 0x0101010101010101ULL;
constexpr Bitboard FILE_B_BB = FILE_A_BB << 1;
constexpr Bitboard FILE_G_BB = FILE_A_BB << 6;
constexpr Bitboard FILE_H_BB = FILE_A_BB << 7;

constexpr Bitboard RANK_1_BB = 0x00000000000000FFULL;
constexpr Bitboard RANK_2_BB = RANK_1_BB << 8;
constexpr Bitboard RANK_3_BB = RANK_1_BB << 16;
constexpr Bitboard RANK_4_BB = RANK_1_BB << 24;
constexpr Bitboard RANK_5_BB = RANK_1_BB << 32;
constexpr Bitboard RANK_6_BB = RANK_1_BB << 40;
constexpr Bitboard RANK_7_BB = RANK_1_BB << 48;
constexpr Bitboard RANK_8_BB = RANK_1_BB << 56;

constexpr Bitboard FILE_BB[8] = {
    FILE_A_BB, FILE_A_BB << 1, FILE_A_BB << 2, FILE_A_BB << 3,
    FILE_A_BB << 4, FILE_A_BB << 5, FILE_A_BB << 6, FILE_A_BB << 7
};

constexpr Bitboard RANK_BB[8] = {
    RANK_1_BB, RANK_2_BB, RANK_3_BB, RANK_4_BB,
    RANK_5_BB, RANK_6_BB, RANK_7_BB, RANK_8_BB
};

inline Bitboard pawn_attacks_bb(Bitboard pawns, Color c) {
    if (c == WHITE) {
        return ((pawns << 9) & ~FILE_A_BB) | ((pawns << 7) & ~FILE_H_BB);
    } else {
        return ((pawns >> 7) & ~FILE_A_BB) | ((pawns >> 9) & ~FILE_H_BB);
    }
}

struct Personality {
    const char* name = "Skyfury";
    double aggression = 1.0;
    double caution = 0.7;
    int contempt = 60;
    int own_pawn = 85;
    int own_queen = 960;
    bool quiet_checks = true;
    // Scale (in [0, 2]) applied to asymmetric personality overlay when NNUE is active.
    // 0.0 = default pure raw NNUE (net.cp + 10, the tested setting); >0 adds asymmetric overlay.
    double nnue_aggression = 0.0;
};

inline Personality make_aggressive_personality() {
    Personality p;
    p.name = "Aggressive";
    p.aggression = 1.0;
    p.caution = 0.7;
    p.contempt = 60;
    p.own_pawn = 85;
    p.own_queen = 960;
    p.quiet_checks = true;
    p.nnue_aggression = 0.0;
    return p;
}

inline Personality make_solid_personality() {
    Personality p;
    p.name = "Solid";
    p.aggression = 1.0;
    p.caution = 1.0;
    p.contempt = 0;
    p.own_pawn = 100;
    p.own_queen = 900;
    p.quiet_checks = false;
    p.nnue_aggression = 0.0;
    return p;
}

struct MoveList {
    Move moves[256];
    int count = 0;

    inline void push(Move m) { moves[count++] = m; }
    inline Move* begin() { return moves; }
    inline Move* end() { return moves + count; }
    inline const Move* begin() const { return moves; }
    inline const Move* end() const { return moves + count; }
};

} // namespace skyfury
