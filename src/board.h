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
#include <string>
#include <sstream>
#include <vector>
#include <cctype>
#include <cstring>

namespace skyfury {

namespace zobrist {

inline uint64_t PIECE_KEYS[2][7][64];
inline uint64_t CASTLE_KEYS[16];
inline uint64_t EP_KEYS[8];
inline uint64_t SIDE_KEY;

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;
    uint64_t seed = 0xBEEF5EEDCAFEBABEULL;
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 7; ++pt)
            for (int sq = 0; sq < 64; ++sq)
                PIECE_KEYS[c][pt][sq] = (pt == 0) ? 0 : splitmix64(seed);
    for (int i = 0; i < 16; ++i)
        CASTLE_KEYS[i] = splitmix64(seed);
    for (int f = 0; f < 8; ++f)
        EP_KEYS[f] = splitmix64(seed);
    SIDE_KEY = splitmix64(seed);
}

} // namespace zobrist

// Castling mask cleared when moving from/to a square:
// e1=4 clears WK|WQ, h1=7 clears WK, a1=0 clears WQ
// e8=60 clears BK|BQ, h8=63 clears BK, a8=56 clears BQ
inline constexpr uint8_t castle_mask_for_sq(int sq) {
    if (sq == 0)  return uint8_t(~WQ_CASTLE);
    if (sq == 4)  return uint8_t(~(WK_CASTLE | WQ_CASTLE));
    if (sq == 7)  return uint8_t(~WK_CASTLE);
    if (sq == 56) return uint8_t(~BQ_CASTLE);
    if (sq == 60) return uint8_t(~(BK_CASTLE | BQ_CASTLE));
    if (sq == 63) return uint8_t(~BK_CASTLE);
    return 0xFF;
}

struct DirtyPiece {
    int count = 0;
    Color color[4];
    PieceType pt[4];
    int sq[4];
    bool added[4]; // true = added, false = removed

    inline void add(Color c, PieceType p, int s) {
        color[count] = c; pt[count] = p; sq[count] = s; added[count] = true; ++count;
    }
    inline void rem(Color c, PieceType p, int s) {
        color[count] = c; pt[count] = p; sq[count] = s; added[count] = false; ++count;
    }
};

struct UndoState {
    uint64_t key;
    uint64_t pawn_key;
    int ep_square;
    int halfmove_clock;
    int plies_from_null;
    uint8_t castling;
    bool ep_hashed;
    PieceType captured;
    Bitboard checkers;
};

class Board {
public:
    Bitboard by_type[7]{};     // 0 unused, 1..6 = P..K
    Bitboard by_color[2]{};    // WHITE, BLACK
    Bitboard occ = 0;
    PieceType piece_on[64]{};
    Color color_on[64]{};
    int king_sq[2]{4, 60};

    Color stm = WHITE;
    uint8_t castling = 0;
    bool ep_hashed = false;
    int ep_square = -1;        // -1 if none, else 0..63 (only stored if legal/pseudo-valid or in FEN, hashed if legal)
    int halfmove_clock = 0;
    int plies_from_null = 0;
    int fullmove_base_ply = 0;
    int hist_ply = 0;
    uint64_t key = 0;
    uint64_t pawn_key = 0;

    Bitboard checkers = 0;

    UndoState history[MAX_GAME_PLY];

    Board() {
        attacks::init();
        zobrist::init();
        set_startpos();
    }

    void clear() {
        std::memset(by_type, 0, sizeof(by_type));
        std::memset(by_color, 0, sizeof(by_color));
        occ = 0;
        for (int s = 0; s < 64; ++s) {
            piece_on[s] = NO_PIECE;
            color_on[s] = NO_COLOR;
        }
        king_sq[WHITE] = 4;
        king_sq[BLACK] = 60;
        stm = WHITE;
        castling = 0;
        ep_hashed = false;
        ep_square = -1;
        halfmove_clock = 0;
        plies_from_null = 0;
        fullmove_base_ply = 0;
        hist_ply = 0;
        key = 0;
        pawn_key = 0;
        checkers = 0;
    }

    inline void put_piece(Color c, PieceType pt, int sq) {
        Bitboard b = sq_bb(sq);
        by_type[pt] |= b;
        by_color[c] |= b;
        occ |= b;
        piece_on[sq] = pt;
        color_on[sq] = c;
        if (pt == KING) king_sq[c] = sq;
        uint64_t pk = zobrist::PIECE_KEYS[c][pt][sq];
        key ^= pk;
        pawn_key ^= -uint64_t(pt == PAWN) & pk;
    }

    inline void remove_piece(Color c, PieceType pt, int sq) {
        Bitboard b = ~sq_bb(sq);
        by_type[pt] &= b;
        by_color[c] &= b;
        occ &= b;
        piece_on[sq] = NO_PIECE;
        color_on[sq] = NO_COLOR;
        uint64_t pk = zobrist::PIECE_KEYS[c][pt][sq];
        key ^= pk;
        pawn_key ^= -uint64_t(pt == PAWN) & pk;
    }

    inline void move_piece_bb(Color c, PieceType pt, int from, int to) {
        Bitboard fb = sq_bb(from), tb = sq_bb(to), ft = fb ^ tb;
        by_type[pt] ^= ft;
        by_color[c] ^= ft;
        occ ^= ft;
        piece_on[from] = NO_PIECE;
        color_on[from] = NO_COLOR;
        piece_on[to] = pt;
        color_on[to] = c;
        if (pt == KING) king_sq[c] = to;
        uint64_t delta = zobrist::PIECE_KEYS[c][pt][from] ^ zobrist::PIECE_KEYS[c][pt][to];
        key ^= delta;
        pawn_key ^= -uint64_t(pt == PAWN) & delta;
    }

    inline Bitboard pieces(PieceType pt) const { return by_type[pt]; }
    inline Bitboard pieces(Color c) const { return by_color[c]; }
    inline Bitboard pieces(PieceType pt, Color c) const { return by_type[pt] & by_color[c]; }
    inline Bitboard pieces(PieceType pt1, PieceType pt2, Color c) const {
        return (by_type[pt1] | by_type[pt2]) & by_color[c];
    }

    inline bool has_non_pawn_material(Color c) const {
        return (by_color[c] & ~(by_type[PAWN] | by_type[KING])) != 0;
    }

    inline bool is_square_attacked(int sq, Color by, Bitboard custom_occ) const {
        if (attacks::PAWN_ATTACKS[~by][sq] & pieces(PAWN, by)) return true;
        if (attacks::KNIGHT_ATTACKS[sq] & pieces(KNIGHT, by)) return true;
        if (attacks::KING_ATTACKS[sq] & pieces(KING, by)) return true;
        if (attacks::rook_attacks(sq, custom_occ) & pieces(ROOK, QUEEN, by)) return true;
        if (attacks::bishop_attacks(sq, custom_occ) & pieces(BISHOP, QUEEN, by)) return true;
        return false;
    }

    inline Bitboard attackers_to(int sq, Color by, Bitboard custom_occ) const {
        return (attacks::PAWN_ATTACKS[~by][sq] & pieces(PAWN, by))
             | (attacks::KNIGHT_ATTACKS[sq] & pieces(KNIGHT, by))
             | (attacks::KING_ATTACKS[sq] & pieces(KING, by))
             | (attacks::rook_attacks(sq, custom_occ) & pieces(ROOK, QUEEN, by))
             | (attacks::bishop_attacks(sq, custom_occ) & pieces(BISHOP, QUEEN, by));
    }

    // Check if an en-passant capture to ep_sq is strictly legal for stm
    inline bool ep_capture_is_legal(int ep_sq) const {
        if (ep_sq < 0) return false;
        Color us = stm, them = ~stm;
        Bitboard cand = attacks::PAWN_ATTACKS[them][ep_sq] & pieces(PAWN, us);
        if (!cand) return false;
        int cap_sq = (us == WHITE) ? (ep_sq - 8) : (ep_sq + 8);
        if (!(pieces(PAWN, them) & sq_bb(cap_sq))) return false;
        int ksq = king_sq[us];
        while (cand) {
            int from = pop_lsb(cand);
            Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(ep_sq);
            if (!(attacks::rook_attacks(ksq, occ_after) & pieces(ROOK, QUEEN, them)) &&
                !(attacks::bishop_attacks(ksq, occ_after) & pieces(BISHOP, QUEEN, them)) &&
                !(attacks::KNIGHT_ATTACKS[ksq] & pieces(KNIGHT, them)) &&
                !(attacks::PAWN_ATTACKS[us][ksq] & (pieces(PAWN, them) ^ sq_bb(cap_sq)))) {
                return true;
            }
        }
        return false;
    }

    inline void update_checkers() {
        Color us = stm, them = ~stm;
        int ksq = king_sq[us];
        checkers = (attacks::PAWN_ATTACKS[us][ksq] & pieces(PAWN, them))
                 | (attacks::KNIGHT_ATTACKS[ksq] & pieces(KNIGHT, them))
                 | (attacks::rook_attacks(ksq, occ) & pieces(ROOK, QUEEN, them))
                 | (attacks::bishop_attacks(ksq, occ) & pieces(BISHOP, QUEEN, them));
    }

    inline Bitboard compute_pinned(Color us) const {
        Color them = ~us;
        int ksq = king_sq[us];
        Bitboard pinned = 0;
        Bitboard snipers = ((attacks::ROOK_PSEUDO[ksq] & pieces(ROOK, QUEEN, them)) |
                            (attacks::BISHOP_PSEUDO[ksq] & pieces(BISHOP, QUEEN, them)));
        Bitboard occ_no_snipers = occ ^ snipers;
        while (snipers) {
            int s = pop_lsb(snipers);
            Bitboard between = attacks::CHECK_RAY_BB[ksq][s] ^ sq_bb(s);
            Bitboard blockers = between & occ_no_snipers;
            if (blockers && (blockers & (blockers - 1)) == 0) {
                pinned |= (blockers & by_color[us]);
            }
        }
        return pinned;
    }

    uint64_t compute_pawn_key_from_scratch() const {
        uint64_t pk = 0;
        for (int c = 0; c < 2; ++c) {
            Bitboard bb = by_type[PAWN] & by_color[c];
            while (bb) {
                int sq = pop_lsb(bb);
                pk ^= zobrist::PIECE_KEYS[c][PAWN][sq];
            }
        }
        return pk;
    }

    void recompute_key() {
        key = 0;
        pawn_key = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (piece_on[sq] != NO_PIECE) {
                uint64_t pk = zobrist::PIECE_KEYS[color_on[sq]][piece_on[sq]][sq];
                key ^= pk;
                if (piece_on[sq] == PAWN) pawn_key ^= pk;
            }
        }
        key ^= zobrist::CASTLE_KEYS[castling & 15];
        if (stm == BLACK) key ^= zobrist::SIDE_KEY;
        ep_hashed = (ep_square >= 0 && ep_capture_is_legal(ep_square));
        if (ep_hashed) {
            key ^= zobrist::EP_KEYS[ep_square & 7];
        }
    }

    bool set_fen(const std::string& fen) {
        clear();
        std::istringstream ss(fen);
        std::string board_str, turn_str, castle_str, ep_str;
        if (!(ss >> board_str >> turn_str >> castle_str >> ep_str)) return false;

        int r = 7, f = 0;
        for (char ch : board_str) {
            if (ch == '/') {
                --r; f = 0;
            } else if (std::isdigit(static_cast<unsigned char>(ch))) {
                f += ch - '0';
            } else {
                if (r < 0 || r > 7 || f < 0 || f > 7) return false;
                Color c = std::isupper(static_cast<unsigned char>(ch)) ? WHITE : BLACK;
                PieceType pt = NO_PIECE;
                switch (std::tolower(static_cast<unsigned char>(ch))) {
                    case 'p': pt = PAWN; break;
                    case 'n': pt = KNIGHT; break;
                    case 'b': pt = BISHOP; break;
                    case 'r': pt = ROOK; break;
                    case 'q': pt = QUEEN; break;
                    case 'k': pt = KING; break;
                    default: return false;
                }
                put_piece(c, pt, (r << 3) | f);
                ++f;
            }
        }

        stm = (turn_str == "b") ? BLACK : WHITE;
        castling = 0;
        for (char ch : castle_str) {
            if (ch == 'K') castling |= WK_CASTLE;
            else if (ch == 'Q') castling |= WQ_CASTLE;
            else if (ch == 'k') castling |= BK_CASTLE;
            else if (ch == 'q') castling |= BQ_CASTLE;
        }
        if (ep_str != "-" && ep_str.size() == 2) {
            int ef = ep_str[0] - 'a';
            int er = ep_str[1] - '1';
            if (ef >= 0 && ef < 8 && er >= 0 && er < 8)
                ep_square = (er << 3) | ef;
        }

        int fullmove = 1;
        if (ss >> halfmove_clock) {
            if (!(ss >> fullmove)) fullmove = 1;
        } else {
            halfmove_clock = 0;
        }
        fullmove_base_ply = std::max(0, (fullmove - 1) * 2 + (stm == BLACK ? 1 : 0));
        hist_ply = 0;
        plies_from_null = 0;
        update_checkers();
        recompute_key();
        return true;
    }

    void set_startpos() {
        set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    std::string to_fen() const {
        std::ostringstream ss;
        const char* chars = " PNBRQK";
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 8; ++f) {
                int sq = (r << 3) | f;
                if (piece_on[sq] == NO_PIECE) {
                    ++empty;
                } else {
                    if (empty > 0) { ss << empty; empty = 0; }
                    char ch = chars[piece_on[sq]];
                    if (color_on[sq] == BLACK) ch = static_cast<char>(std::tolower(ch));
                    ss << ch;
                }
            }
            if (empty > 0) ss << empty;
            if (r > 0) ss << '/';
        }
        ss << (stm == WHITE ? " w " : " b ");
        if (castling == 0) ss << '-';
        else {
            if (castling & WK_CASTLE) ss << 'K';
            if (castling & WQ_CASTLE) ss << 'Q';
            if (castling & BK_CASTLE) ss << 'k';
            if (castling & BQ_CASTLE) ss << 'q';
        }
        ss << ' ';
        if (ep_square >= 0) {
            ss << char('a' + (ep_square & 7)) << char('1' + (ep_square >> 3));
        } else {
            ss << '-';
        }
        int total_ply = fullmove_base_ply + hist_ply;
        ss << ' ' << halfmove_clock << ' ' << (total_ply / 2 + 1);
        return ss.str();
    }

    inline int ply_from_start() const { return fullmove_base_ply + hist_ply; }

    // Drop history entries that can never matter again, so very long games cannot overflow history[]
    // (MAX_GAME_PLY entries). Repetition detection looks back at most halfmove_clock plies, so everything older than
    // the last capture or pawn move is dead. ply_from_start() is unchanged. Call only between searches (e.g. while
    // replaying a GUI's move list), never during a search: unmake_move must not cross the compacted part.
    inline void compact_history() {
        // Also cap at the compaction threshold: with no capture or pawn move for hundreds of plies, halfmove_clock alone
        // would keep everything and overflow history[]. Repetition checks clamp their scan at index 0.
        int keep = std::min({hist_ply, halfmove_clock + 2, MAX_GAME_PLY - 4 * MAX_PLY});
        int drop = hist_ply - keep;
        if (drop <= 0) return;
        std::memmove(history, history + drop, sizeof(UndoState) * static_cast<size_t>(keep));
        hist_ply = keep;
        fullmove_base_ply += drop;
    }
    inline bool in_check() const { return checkers != 0; }

    // Make move with optional DirtyPiece tracking for incremental NNUE
    inline void make_move(Move m, DirtyPiece* dp = nullptr) {
        UndoState& st = history[hist_ply++];
        st.key = key;
        st.pawn_key = pawn_key;
        st.ep_square = ep_square;
        st.halfmove_clock = halfmove_clock;
        st.plies_from_null = plies_from_null;
        st.castling = castling;
        st.ep_hashed = ep_hashed;
        st.captured = NO_PIECE;
        st.checkers = checkers;

        // Remove old EP hash if it was hashed (O(1), no redundant ep_capture_is_legal!)
        if (ep_hashed) {
            key ^= zobrist::EP_KEYS[ep_square & 7];
            ep_hashed = false;
        }
        ep_square = -1;

        Color us = stm, them = ~stm;
        int from = move_from(m);
        int to = move_to(m);
        uint16_t flags = move_flags(m);
        PieceType moved = piece_on[from];

        ++halfmove_clock;
        ++plies_from_null;
        if (moved == PAWN) halfmove_clock = 0;

        if (flags == MF_KING_CASTLE) {
            int r_from = (us == WHITE) ? 7 : 63;
            int r_to   = (us == WHITE) ? 5 : 61;
            move_piece_bb(us, KING, from, to);
            move_piece_bb(us, ROOK, r_from, r_to);
            if (dp) {
                dp->rem(us, KING, from); dp->add(us, KING, to);
                dp->rem(us, ROOK, r_from); dp->add(us, ROOK, r_to);
            }
        } else if (flags == MF_QUEEN_CASTLE) {
            int r_from = (us == WHITE) ? 0 : 56;
            int r_to   = (us == WHITE) ? 3 : 59;
            move_piece_bb(us, KING, from, to);
            move_piece_bb(us, ROOK, r_from, r_to);
            if (dp) {
                dp->rem(us, KING, from); dp->add(us, KING, to);
                dp->rem(us, ROOK, r_from); dp->add(us, ROOK, r_to);
            }
        } else if (flags == MF_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            st.captured = PAWN;
            halfmove_clock = 0;
            remove_piece(them, PAWN, cap_sq);
            move_piece_bb(us, PAWN, from, to);
            if (dp) {
                dp->rem(them, PAWN, cap_sq);
                dp->rem(us, PAWN, from);
                dp->add(us, PAWN, to);
            }
        } else {
            if (piece_on[to] != NO_PIECE) {
                st.captured = piece_on[to];
                halfmove_clock = 0;
                remove_piece(them, st.captured, to);
                if (dp) dp->rem(them, st.captured, to);
            }
            if (flags & 8) {
                PieceType promo = move_promo_piece(m);
                remove_piece(us, PAWN, from);
                put_piece(us, promo, to);
                if (dp) {
                    dp->rem(us, PAWN, from);
                    dp->add(us, promo, to);
                }
            } else {
                move_piece_bb(us, moved, from, to);
                if (dp) {
                    dp->rem(us, moved, from);
                    dp->add(us, moved, to);
                }
                if (flags == MF_DOUBLE_PUSH) {
                    ep_square = (from + to) >> 1;
                }
            }
        }

        // Update castling rights
        uint8_t new_castle = castling & castle_mask_for_sq(from) & castle_mask_for_sq(to);
        if (new_castle != castling) {
            key ^= zobrist::CASTLE_KEYS[castling] ^ zobrist::CASTLE_KEYS[new_castle];
            castling = new_castle;
        }

        stm = them;
        key ^= zobrist::SIDE_KEY;

        if (ep_square >= 0 && ep_capture_is_legal(ep_square)) {
            key ^= zobrist::EP_KEYS[ep_square & 7];
            ep_hashed = true;
        }

        update_checkers();
    }

    inline void unmake_move(Move m) {
        const UndoState& st = history[--hist_ply];
        Color them = stm, us = ~stm;
        stm = us;

        int from = move_from(m);
        int to = move_to(m);
        uint16_t flags = move_flags(m);

        if (flags == MF_KING_CASTLE) {
            int r_from = (us == WHITE) ? 7 : 63;
            int r_to   = (us == WHITE) ? 5 : 61;
            move_piece_bb(us, KING, to, from);
            move_piece_bb(us, ROOK, r_to, r_from);
        } else if (flags == MF_QUEEN_CASTLE) {
            int r_from = (us == WHITE) ? 0 : 56;
            int r_to   = (us == WHITE) ? 3 : 59;
            move_piece_bb(us, KING, to, from);
            move_piece_bb(us, ROOK, r_to, r_from);
        } else if (flags == MF_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            move_piece_bb(us, PAWN, to, from);
            put_piece(them, PAWN, cap_sq);
        } else {
            if (flags & 8) {
                PieceType promo = move_promo_piece(m);
                remove_piece(us, promo, to);
                put_piece(us, PAWN, from);
            } else {
                move_piece_bb(us, piece_on[to], to, from);
            }
            if (st.captured != NO_PIECE) {
                put_piece(them, st.captured, to);
            }
        }

        key = st.key;
        pawn_key = st.pawn_key;
        ep_square = st.ep_square;
        ep_hashed = st.ep_hashed;
        halfmove_clock = st.halfmove_clock;
        plies_from_null = st.plies_from_null;
        castling = st.castling;
        checkers = st.checkers;
    }

    inline void make_null_move() {
        UndoState& st = history[hist_ply++];
        st.key = key;
        st.pawn_key = pawn_key;
        st.ep_square = ep_square;
        st.halfmove_clock = halfmove_clock;
        st.plies_from_null = plies_from_null;
        st.castling = castling;
        st.ep_hashed = ep_hashed;
        st.captured = NO_PIECE;
        st.checkers = checkers;

        if (ep_hashed) {
            key ^= zobrist::EP_KEYS[ep_square & 7];
            ep_hashed = false;
        }
        ep_square = -1;
        ++halfmove_clock;
        plies_from_null = 0;
        stm = ~stm;
        key ^= zobrist::SIDE_KEY;
        checkers = 0; // Opponent could not already be in check on our turn
    }

    inline void unmake_null_move() {
        const UndoState& st = history[--hist_ply];
        stm = ~stm;
        key = st.key;
        pawn_key = st.pawn_key;
        ep_square = st.ep_square;
        ep_hashed = st.ep_hashed;
        halfmove_clock = st.halfmove_clock;
        plies_from_null = st.plies_from_null;
        castling = st.castling;
        checkers = st.checkers;
    }

    // Repetition detection (bounded by both halfmove_clock and plies_from_null so null moves never cause false draws)
    inline bool is_repetition(int count = 2) const {
        int needed = count - 1;
        if (needed <= 0) return true;
        int max_back = std::min(halfmove_clock, plies_from_null);
        int min_idx = std::max(0, hist_ply - max_back);
        int hits = 0;
        for (int i = hist_ply - 2; i >= min_idx; i -= 2) {
            if (history[i].key == key) {
                if (++hits >= needed) return true;
            }
        }
        return false;
    }

    inline bool is_insufficient_material() const {
        if (by_type[PAWN] | by_type[ROOK] | by_type[QUEEN]) return false;
        Bitboard minors = by_type[KNIGHT] | by_type[BISHOP];
        if (popcount(minors) <= 1) return true;
        if (by_type[KNIGHT] == 0) {
            constexpr Bitboard LIGHT_SQ = 0x55AA55AA55AA55AAULL;
            constexpr Bitboard DARK_SQ  = 0xAA55AA55AA55AA55ULL;
            if ((by_type[BISHOP] & LIGHT_SQ) == 0 || (by_type[BISHOP] & DARK_SQ) == 0)
                return true;
        }
        return false;
    }

    // ------------------------------------------------------------------
    // Pin-aware & check-evasion-aware Legal Move Generation
    // ------------------------------------------------------------------
    void generate_legal(MoveList& out) const {
        out.count = 0;
        Color us = stm, them = ~stm;
        int ksq = king_sq[us];
        Bitboard our_occ = by_color[us];
        Bitboard their_occ = by_color[them];
        Bitboard empty = ~occ;

        // 1. King moves (always legal if destination is not friendly and not attacked on occ ^ king)
        Bitboard occ_no_king = occ ^ sq_bb(ksq);
        Bitboard k_targets = attacks::KING_ATTACKS[ksq] & ~our_occ;
        while (k_targets) {
            int to = pop_lsb(k_targets);
            if (!is_square_attacked(to, them, occ_no_king)) {
                out.push(make_move_code(ksq, to, (their_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        int num_checkers = popcount(checkers);
        if (num_checkers >= 2) {
            return; // Double check: only king moves are legal
        }

        Bitboard pinned = compute_pinned(us);

        // Mask of valid destination squares for non-king moves:
        // all non-friendly squares if not in check; checker + between ray if single check.
        Bitboard target_mask = ~our_occ;
        if (num_checkers == 1) {
            int csq = ctzll(checkers);
            target_mask = attacks::CHECK_RAY_BB[ksq][csq];
        }

        // Castling (only when not in check)
        if (num_checkers == 0) {
            if (us == WHITE) {
                if ((castling & WK_CASTLE) && !(occ & (sq_bb(5) | sq_bb(6)))) {
                    if (!is_square_attacked(5, BLACK, occ) && !is_square_attacked(6, BLACK, occ))
                        out.push(make_move_code(4, 6, MF_KING_CASTLE));
                }
                if ((castling & WQ_CASTLE) && !(occ & (sq_bb(1) | sq_bb(2) | sq_bb(3)))) {
                    if (!is_square_attacked(3, BLACK, occ) && !is_square_attacked(2, BLACK, occ))
                        out.push(make_move_code(4, 2, MF_QUEEN_CASTLE));
                }
            } else {
                if ((castling & BK_CASTLE) && !(occ & (sq_bb(61) | sq_bb(62)))) {
                    if (!is_square_attacked(61, WHITE, occ) && !is_square_attacked(62, WHITE, occ))
                        out.push(make_move_code(60, 62, MF_KING_CASTLE));
                }
                if ((castling & BQ_CASTLE) && !(occ & (sq_bb(57) | sq_bb(58) | sq_bb(59)))) {
                    if (!is_square_attacked(59, WHITE, occ) && !is_square_attacked(58, WHITE, occ))
                        out.push(make_move_code(60, 58, MF_QUEEN_CASTLE));
                }
            }
        }

        // 2. Knights (pinned knights can NEVER move!)
        Bitboard knights = pieces(KNIGHT, us) & ~pinned;
        while (knights) {
            int from = pop_lsb(knights);
            Bitboard t = attacks::KNIGHT_ATTACKS[from] & target_mask;
            while (t) {
                int to = pop_lsb(t);
                out.push(make_move_code(from, to, (their_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        // 3. Bishops & Queens (diagonal) + Rooks & Queens (orthogonal)
        Bitboard bishops = pieces(BISHOP, us);
        while (bishops) {
            int from = pop_lsb(bishops);
            Bitboard t = attacks::bishop_attacks(from, occ) & target_mask;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) {
                int to = pop_lsb(t);
                out.push(make_move_code(from, to, (their_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        Bitboard rooks = pieces(ROOK, us);
        while (rooks) {
            int from = pop_lsb(rooks);
            Bitboard t = attacks::rook_attacks(from, occ) & target_mask;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) {
                int to = pop_lsb(t);
                out.push(make_move_code(from, to, (their_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        Bitboard queens = pieces(QUEEN, us);
        while (queens) {
            int from = pop_lsb(queens);
            Bitboard t = attacks::queen_attacks(from, occ) & target_mask;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) {
                int to = pop_lsb(t);
                out.push(make_move_code(from, to, (their_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
            }
        }

        // 4. Pawns
        Bitboard pawns = pieces(PAWN, us);
        Bitboard promo_rank = (us == WHITE) ? RANK_8_BB : RANK_1_BB;
        Bitboard rank3 = (us == WHITE) ? RANK_3_BB : RANK_6_BB;
        int up = (us == WHITE) ? 8 : -8;

        // Unpinned pawns (bulk bitboard generation)
        Bitboard free_pawns = pawns & ~pinned;
        Bitboard push1 = ((us == WHITE) ? (free_pawns << 8) : (free_pawns >> 8)) & empty;
        Bitboard push2 = (((us == WHITE) ? ((push1 & rank3) << 8) : ((push1 & rank3) >> 8)) & empty) & target_mask;
        push1 &= target_mask;

        Bitboard p1_promo = push1 & promo_rank;
        Bitboard p1_quiet = push1 & ~promo_rank;
        while (p1_quiet) {
            int to = pop_lsb(p1_quiet);
            out.push(make_move_code(to - up, to, MF_QUIET));
        }
        while (p1_promo) {
            int to = pop_lsb(p1_promo);
            int from = to - up;
            out.push(make_move_code(from, to, MF_PROMO_Q));
            out.push(make_move_code(from, to, MF_PROMO_R));
            out.push(make_move_code(from, to, MF_PROMO_B));
            out.push(make_move_code(from, to, MF_PROMO_N));
        }
        while (push2) {
            int to = pop_lsb(push2);
            out.push(make_move_code(to - 2 * up, to, MF_DOUBLE_PUSH));
        }

        // Unpinned pawn captures
        int cap_l = (us == WHITE) ? 7 : -9;
        int cap_r = (us == WHITE) ? 9 : -7;
        Bitboard att_l = ((us == WHITE) ? ((free_pawns & ~FILE_A_BB) << 7) : ((free_pawns & ~FILE_A_BB) >> 9)) & their_occ & target_mask;
        Bitboard att_r = ((us == WHITE) ? ((free_pawns & ~FILE_H_BB) << 9) : ((free_pawns & ~FILE_H_BB) >> 7)) & their_occ & target_mask;

        auto emit_caps = [&](Bitboard bb, int delta) {
            Bitboard cp = bb & promo_rank;
            Bitboard cn = bb & ~promo_rank;
            while (cn) {
                int to = pop_lsb(cn);
                out.push(make_move_code(to - delta, to, MF_CAPTURE));
            }
            while (cp) {
                int to = pop_lsb(cp);
                int from = to - delta;
                out.push(make_move_code(from, to, MF_CPROMO_Q));
                out.push(make_move_code(from, to, MF_CPROMO_R));
                out.push(make_move_code(from, to, MF_CPROMO_B));
                out.push(make_move_code(from, to, MF_CPROMO_N));
            }
        };
        emit_caps(att_l, cap_l);
        emit_caps(att_r, cap_r);

        // Pinned pawns (rare: 0-2 pawns)
        Bitboard pin_pawns = pawns & pinned;
        while (pin_pawns) {
            int from = pop_lsb(pin_pawns);
            Bitboard pray = attacks::PIN_LINE_BB[ksq][from] & target_mask;
            int to1 = from + up;
            if ((empty & sq_bb(to1))) {
                if (pray & sq_bb(to1)) {
                    if (promo_rank & sq_bb(to1)) {
                        out.push(make_move_code(from, to1, MF_PROMO_Q));
                        out.push(make_move_code(from, to1, MF_PROMO_R));
                        out.push(make_move_code(from, to1, MF_PROMO_B));
                        out.push(make_move_code(from, to1, MF_PROMO_N));
                    } else {
                        out.push(make_move_code(from, to1, MF_QUIET));
                    }
                }
                if ((rank3 & sq_bb(to1))) {
                    int to2 = to1 + up;
                    if ((empty & sq_bb(to2)) && (pray & sq_bb(to2))) {
                        out.push(make_move_code(from, to2, MF_DOUBLE_PUSH));
                    }
                }
            }
            Bitboard pcaps = attacks::PAWN_ATTACKS[us][from] & their_occ & pray;
            while (pcaps) {
                int to = pop_lsb(pcaps);
                if (promo_rank & sq_bb(to)) {
                    out.push(make_move_code(from, to, MF_CPROMO_Q));
                    out.push(make_move_code(from, to, MF_CPROMO_R));
                    out.push(make_move_code(from, to, MF_CPROMO_B));
                    out.push(make_move_code(from, to, MF_CPROMO_N));
                } else {
                    out.push(make_move_code(from, to, MF_CAPTURE));
                }
            }
        }

        // En passant (tested with exact post-EP occupancy for all pin/check interactions)
        if (ep_square >= 0) {
            Bitboard ep_cand = attacks::PAWN_ATTACKS[them][ep_square] & pawns;
            int cap_sq = (us == WHITE) ? (ep_square - 8) : (ep_square + 8);
            while (ep_cand) {
                int from = pop_lsb(ep_cand);
                Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(ep_square);
                if (!(attacks::rook_attacks(ksq, occ_after) & pieces(ROOK, QUEEN, them)) &&
                    !(attacks::bishop_attacks(ksq, occ_after) & pieces(BISHOP, QUEEN, them)) &&
                    !(attacks::KNIGHT_ATTACKS[ksq] & pieces(KNIGHT, them)) &&
                    !(attacks::PAWN_ATTACKS[us][ksq] & (pieces(PAWN, them) ^ sq_bb(cap_sq)))) {
                    out.push(make_move_code(from, ep_square, MF_EP_CAPTURE));
                }
            }
        }
    }

    // Specialized QSearch tactical move generator (when NOT in check):
    // Legal captures (only Q-promotions, no underpromotions) + legal quiet Q-promotions.
    // Matches the original Python prototype.
    void generate_qsearch_tactical(MoveList& out) const {
        out.count = 0;
        Color us = stm, them = ~stm;
        int ksq = king_sq[us];
        Bitboard their_occ = by_color[them];
        Bitboard empty = ~occ;

        // King captures
        Bitboard occ_no_king = occ ^ sq_bb(ksq);
        Bitboard k_caps = attacks::KING_ATTACKS[ksq] & their_occ;
        while (k_caps) {
            int to = pop_lsb(k_caps);
            if (!is_square_attacked(to, them, occ_no_king))
                out.push(make_move_code(ksq, to, MF_CAPTURE));
        }

        // Knights
        Bitboard pinned = compute_pinned(us);
        Bitboard knights = pieces(KNIGHT, us) & ~pinned;
        while (knights) {
            int from = pop_lsb(knights);
            Bitboard t = attacks::KNIGHT_ATTACKS[from] & their_occ;
            while (t) out.push(make_move_code(from, pop_lsb(t), MF_CAPTURE));
        }

        // Bishops, Rooks, Queens
        Bitboard bishops = pieces(BISHOP, us);
        while (bishops) {
            int from = pop_lsb(bishops);
            Bitboard t = attacks::bishop_attacks(from, occ) & their_occ;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) out.push(make_move_code(from, pop_lsb(t), MF_CAPTURE));
        }
        Bitboard rooks = pieces(ROOK, us);
        while (rooks) {
            int from = pop_lsb(rooks);
            Bitboard t = attacks::rook_attacks(from, occ) & their_occ;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) out.push(make_move_code(from, pop_lsb(t), MF_CAPTURE));
        }
        Bitboard queens = pieces(QUEEN, us);
        while (queens) {
            int from = pop_lsb(queens);
            Bitboard t = attacks::queen_attacks(from, occ) & their_occ;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) out.push(make_move_code(from, pop_lsb(t), MF_CAPTURE));
        }

        // Pawn captures (Q-promo only on 8th/1st) + quiet Q-promotions
        Bitboard pawns = pieces(PAWN, us);
        Bitboard promo_rank = (us == WHITE) ? RANK_8_BB : RANK_1_BB;
        int up = (us == WHITE) ? 8 : -8;
        int cap_l = (us == WHITE) ? 7 : -9;
        int cap_r = (us == WHITE) ? 9 : -7;

        Bitboard free_pawns = pawns & ~pinned;
        Bitboard att_l = ((us == WHITE) ? ((free_pawns & ~FILE_A_BB) << 7) : ((free_pawns & ~FILE_A_BB) >> 9)) & their_occ;
        Bitboard att_r = ((us == WHITE) ? ((free_pawns & ~FILE_H_BB) << 9) : ((free_pawns & ~FILE_H_BB) >> 7)) & their_occ;

        auto emit_q_caps = [&](Bitboard bb, int delta) {
            Bitboard cp = bb & promo_rank;
            Bitboard cn = bb & ~promo_rank;
            while (cn) { int to = pop_lsb(cn); out.push(make_move_code(to - delta, to, MF_CAPTURE)); }
            while (cp) { int to = pop_lsb(cp); out.push(make_move_code(to - delta, to, MF_CPROMO_Q)); }
        };
        emit_q_caps(att_l, cap_l);
        emit_q_caps(att_r, cap_r);

        // Quiet Q-promotions (unpinned)
        Bitboard q_promos = (((us == WHITE) ? (free_pawns << 8) : (free_pawns >> 8)) & empty) & promo_rank;
        while (q_promos) {
            int to = pop_lsb(q_promos);
            out.push(make_move_code(to - up, to, MF_PROMO_Q));
        }

        // Pinned pawns
        Bitboard pin_pawns = pawns & pinned;
        while (pin_pawns) {
            int from = pop_lsb(pin_pawns);
            Bitboard pray = attacks::PIN_LINE_BB[ksq][from];
            Bitboard pcaps = attacks::PAWN_ATTACKS[us][from] & their_occ & pray;
            while (pcaps) {
                int to = pop_lsb(pcaps);
                out.push(make_move_code(from, to, (promo_rank & sq_bb(to)) ? MF_CPROMO_Q : MF_CAPTURE));
            }
            int to1 = from + up;
            if ((promo_rank & sq_bb(to1)) && (empty & sq_bb(to1)) && (pray & sq_bb(to1))) {
                out.push(make_move_code(from, to1, MF_PROMO_Q));
            }
        }

        // En passant
        if (ep_square >= 0) {
            Bitboard ep_cand = attacks::PAWN_ATTACKS[them][ep_square] & pawns;
            int cap_sq = (us == WHITE) ? (ep_square - 8) : (ep_square + 8);
            while (ep_cand) {
                int from = pop_lsb(ep_cand);
                Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(ep_square);
                if (!(attacks::rook_attacks(ksq, occ_after) & pieces(ROOK, QUEEN, them)) &&
                    !(attacks::bishop_attacks(ksq, occ_after) & pieces(BISHOP, QUEEN, them))) {
                    out.push(make_move_code(from, ep_square, MF_EP_CAPTURE));
                }
            }
        }
    }

    // Exact match to quiet_checks(board) in the original Python prototype (called when NOT in check at qply == 0):
    // Appends legal quiet (non-capture, non-promotion) moves that give check.
    void append_quiet_checks(MoveList& out) const {
        Color us = stm, them = ~stm;
        int ksq = king_sq[us];
        int eksq = king_sq[them];
        Bitboard empty = ~occ;

        Bitboard diag_ek = attacks::bishop_attacks(eksq, occ);
        Bitboard orth_ek = attacks::rook_attacks(eksq, occ);
        Bitboard rays_ek = diag_ek | orth_ek;
        Bitboard pawn_chk = attacks::PAWN_ATTACKS[them][eksq];
        Bitboard knight_chk = attacks::KNIGHT_ATTACKS[eksq];

        auto test_and_add = [&](Move m, PieceType moved_pt) {
            int from = move_from(m);
            int to = move_to(m);
            uint16_t fl = move_flags(m);
            if (fl == MF_KING_CASTLE || fl == MF_QUEEN_CASTLE) {
                int r_from = (fl == MF_KING_CASTLE) ? ((us == WHITE) ? 7 : 63) : ((us == WHITE) ? 0 : 56);
                int r_to   = (fl == MF_KING_CASTLE) ? ((us == WHITE) ? 5 : 61) : ((us == WHITE) ? 3 : 59);
                Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(r_from)) | sq_bb(to) | sq_bb(r_to);
                Bitboard rq = (pieces(ROOK, QUEEN, us) ^ sq_bb(r_from)) | sq_bb(r_to);
                if ((attacks::rook_attacks(eksq, occ_after) & rq) ||
                    (attacks::bishop_attacks(eksq, occ_after) & pieces(BISHOP, QUEEN, us))) {
                    out.push(m);
                }
                return;
            }
            // Fast pre-filter: either 'from' was on a ray from eksq (potential discovered check)
            // or 'to' directly attacks eksq.
            bool direct = false;
            Bitboard tb = sq_bb(to);
            switch (moved_pt) {
                case PAWN:   direct = (tb & pawn_chk) != 0; break;
                case KNIGHT: direct = (tb & knight_chk) != 0; break;
                case BISHOP: direct = (tb & diag_ek) != 0; break;
                case ROOK:   direct = (tb & orth_ek) != 0; break;
                case QUEEN:  direct = (tb & rays_ek) != 0; break;
                case KING:   direct = false; break;
                default: break;
            }
            if (direct) {
                out.push(m);
                return;
            }
            if (sq_bb(from) & rays_ek) {
                // Verify discovered check with updated occupancy (handles moving along same ray)
                Bitboard occ_after = (occ ^ sq_bb(from)) | tb;
                Bitboard rq = pieces(ROOK, QUEEN, us);
                Bitboard bq = pieces(BISHOP, QUEEN, us);
                if (moved_pt == ROOK || moved_pt == QUEEN)   rq = (rq ^ sq_bb(from)) | tb;
                if (moved_pt == BISHOP || moved_pt == QUEEN) bq = (bq ^ sq_bb(from)) | tb;
                if ((attacks::rook_attacks(eksq, occ_after) & rq) ||
                    (attacks::bishop_attacks(eksq, occ_after) & bq)) {
                    out.push(m);
                }
            }
        };

        // King quiet moves (only discovered checks or castling can give check)
        if (sq_bb(ksq) & rays_ek) {
            Bitboard occ_no_king = occ ^ sq_bb(ksq);
            Bitboard kt = attacks::KING_ATTACKS[ksq] & empty;
            while (kt) {
                int to = pop_lsb(kt);
                if (!is_square_attacked(to, them, occ_no_king))
                    test_and_add(make_move_code(ksq, to, MF_QUIET), KING);
            }
        }
        // Castling checks
        if (us == WHITE) {
            if ((castling & WK_CASTLE) && !(occ & (sq_bb(5) | sq_bb(6))) &&
                !is_square_attacked(5, BLACK, occ) && !is_square_attacked(6, BLACK, occ))
                test_and_add(make_move_code(4, 6, MF_KING_CASTLE), KING);
            if ((castling & WQ_CASTLE) && !(occ & (sq_bb(1) | sq_bb(2) | sq_bb(3))) &&
                !is_square_attacked(3, BLACK, occ) && !is_square_attacked(2, BLACK, occ))
                test_and_add(make_move_code(4, 2, MF_QUEEN_CASTLE), KING);
        } else {
            if ((castling & BK_CASTLE) && !(occ & (sq_bb(61) | sq_bb(62))) &&
                !is_square_attacked(61, WHITE, occ) && !is_square_attacked(62, WHITE, occ))
                test_and_add(make_move_code(60, 62, MF_KING_CASTLE), KING);
            if ((castling & BQ_CASTLE) && !(occ & (sq_bb(57) | sq_bb(58) | sq_bb(59))) &&
                !is_square_attacked(59, WHITE, occ) && !is_square_attacked(58, WHITE, occ))
                test_and_add(make_move_code(60, 58, MF_QUEEN_CASTLE), KING);
        }

        // Knights
        Bitboard pinned = compute_pinned(us);
        Bitboard knights = pieces(KNIGHT, us) & ~pinned;
        while (knights) {
            int from = pop_lsb(knights);
            Bitboard mask = (sq_bb(from) & rays_ek) ? empty : (empty & knight_chk);
            Bitboard t = attacks::KNIGHT_ATTACKS[from] & mask;
            while (t) test_and_add(make_move_code(from, pop_lsb(t), MF_QUIET), KNIGHT);
        }

        // Bishops, Rooks, Queens
        Bitboard bishops = pieces(BISHOP, us);
        while (bishops) {
            int from = pop_lsb(bishops);
            Bitboard mask = (sq_bb(from) & rays_ek) ? empty : (empty & diag_ek);
            Bitboard t = attacks::bishop_attacks(from, occ) & mask;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) test_and_add(make_move_code(from, pop_lsb(t), MF_QUIET), BISHOP);
        }
        Bitboard rooks = pieces(ROOK, us);
        while (rooks) {
            int from = pop_lsb(rooks);
            Bitboard mask = (sq_bb(from) & rays_ek) ? empty : (empty & orth_ek);
            Bitboard t = attacks::rook_attacks(from, occ) & mask;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) test_and_add(make_move_code(from, pop_lsb(t), MF_QUIET), ROOK);
        }
        Bitboard queens = pieces(QUEEN, us);
        while (queens) {
            int from = pop_lsb(queens);
            Bitboard t = attacks::queen_attacks(from, occ) & empty & rays_ek;
            if (pinned & sq_bb(from)) t &= attacks::PIN_LINE_BB[ksq][from];
            while (t) test_and_add(make_move_code(from, pop_lsb(t), MF_QUIET), QUEEN);
        }

        // Quiet non-promo pawn pushes
        Bitboard promo_rank = (us == WHITE) ? RANK_8_BB : RANK_1_BB;
        Bitboard rank3 = (us == WHITE) ? RANK_3_BB : RANK_6_BB;
        int up = (us == WHITE) ? 8 : -8;
        Bitboard pawns = pieces(PAWN, us);
        while (pawns) {
            int from = pop_lsb(pawns);
            Bitboard pray = (pinned & sq_bb(from)) ? attacks::PIN_LINE_BB[ksq][from] : ~0ULL;
            int to1 = from + up;
            if ((empty & sq_bb(to1)) && !(promo_rank & sq_bb(to1))) {
                if (pray & sq_bb(to1))
                    test_and_add(make_move_code(from, to1, MF_QUIET), PAWN);
                if (rank3 & sq_bb(to1)) {
                    int to2 = to1 + up;
                    if ((empty & sq_bb(to2)) && (pray & sq_bb(to2)))
                        test_and_add(make_move_code(from, to2, MF_DOUBLE_PUSH), PAWN);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Fast Legality, Check Detection & Static Exchange Evaluation (SEE)
    // ------------------------------------------------------------------
    bool is_pseudo_legal(Move m) const {
        if (m == MOVE_NONE) return false;
        int from = move_from(m);
        int to = move_to(m);
        uint16_t fl = move_flags(m);
        Color us = stm, them = ~stm;
        PieceType pt = piece_on[from];
        if (pt == NO_PIECE || color_on[from] != us) return false;
        if (color_on[to] == us) return false;

        int ksq = king_sq[us];
        if (checkers && (checkers & (checkers - 1)) && pt != KING) return false;

        Bitboard tb = sq_bb(to);
        if (fl == MF_KING_CASTLE) {
            if (pt != KING || checkers) return false;
            if (us == WHITE) {
                return from == 4 && to == 6 && (castling & WK_CASTLE) &&
                       !(occ & (sq_bb(5) | sq_bb(6))) &&
                       !is_square_attacked(5, BLACK, occ) && !is_square_attacked(6, BLACK, occ);
            } else {
                return from == 60 && to == 62 && (castling & BK_CASTLE) &&
                       !(occ & (sq_bb(61) | sq_bb(62))) &&
                       !is_square_attacked(61, WHITE, occ) && !is_square_attacked(62, WHITE, occ);
            }
        }
        if (fl == MF_QUEEN_CASTLE) {
            if (pt != KING || checkers) return false;
            if (us == WHITE) {
                return from == 4 && to == 2 && (castling & WQ_CASTLE) &&
                       !(occ & (sq_bb(1) | sq_bb(2) | sq_bb(3))) &&
                       !is_square_attacked(3, BLACK, occ) && !is_square_attacked(2, BLACK, occ);
            } else {
                return from == 60 && to == 58 && (castling & BQ_CASTLE) &&
                       !(occ & (sq_bb(57) | sq_bb(58) | sq_bb(59))) &&
                       !is_square_attacked(59, WHITE, occ) && !is_square_attacked(58, WHITE, occ);
            }
        }
        if (fl == MF_EP_CAPTURE) {
            if (pt != PAWN || to != ep_square || piece_on[to] != NO_PIECE) return false;
            if (!(attacks::PAWN_ATTACKS[us][from] & tb)) return false;
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            return (pieces(PAWN, them) & sq_bb(cap_sq)) != 0;
        }

        int up = (us == WHITE) ? 8 : -8;
        Bitboard promo_rank = (us == WHITE) ? RANK_8_BB : RANK_1_BB;

        if (fl == MF_DOUBLE_PUSH) {
            if (pt != PAWN || piece_on[to] != NO_PIECE) return false;
            Bitboard start_rank = (us == WHITE) ? RANK_2_BB : RANK_7_BB;
            if (!(start_rank & sq_bb(from)) || to != from + 2 * up || piece_on[from + up] != NO_PIECE) return false;
        } else if (fl >= MF_PROMO_N) {
            if (pt != PAWN || !(promo_rank & tb)) return false;
            if (fl >= MF_CPROMO_N) {
                if (piece_on[to] == NO_PIECE || !(attacks::PAWN_ATTACKS[us][from] & tb)) return false;
            } else {
                if (piece_on[to] != NO_PIECE || to != from + up) return false;
            }
        } else if (fl == MF_CAPTURE || fl == MF_QUIET) {
            if ((fl == MF_CAPTURE) != (piece_on[to] != NO_PIECE)) return false;
            if (pt == PAWN) {
                if (promo_rank & tb) return false;
                if (fl == MF_CAPTURE) {
                    if (!(attacks::PAWN_ATTACKS[us][from] & tb)) return false;
                } else {
                    if (to != from + up) return false;
                }
            } else {
                Bitboard att = 0;
                switch (pt) {
                    case KNIGHT: att = attacks::KNIGHT_ATTACKS[from]; break;
                    case BISHOP: att = attacks::bishop_attacks(from, occ); break;
                    case ROOK:   att = attacks::rook_attacks(from, occ); break;
                    case QUEEN:  att = attacks::queen_attacks(from, occ); break;
                    case KING:   att = attacks::KING_ATTACKS[from]; break;
                    default: return false;
                }
                if (!(att & tb)) return false;
            }
        } else {
            return false;
        }

        if (checkers && pt != KING) {
            int csq = ctzll(checkers);
            if (!(attacks::CHECK_RAY_BB[ksq][csq] & tb)) return false;
        }
        return true;
    }

    bool is_legal(Move m) const {
        Color us = stm, them = ~stm;
        int ksq = king_sq[us];
        int from = move_from(m);
        int to = move_to(m);
        uint16_t fl = move_flags(m);
        if (fl == MF_KING_CASTLE || fl == MF_QUEEN_CASTLE) return true;
        if (piece_on[from] == KING) {
            return !is_square_attacked(to, them, occ ^ sq_bb(ksq));
        }
        if (fl == MF_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(to);
            return !(attacks::rook_attacks(ksq, occ_after) & pieces(ROOK, QUEEN, them)) &&
                   !(attacks::bishop_attacks(ksq, occ_after) & pieces(BISHOP, QUEEN, them)) &&
                   !(attacks::KNIGHT_ATTACKS[ksq] & pieces(KNIGHT, them)) &&
                   !(attacks::PAWN_ATTACKS[us][ksq] & (pieces(PAWN, them) ^ sq_bb(cap_sq)));
        }
        Bitboard pinned = compute_pinned(us);
        if (pinned & sq_bb(from)) {
            return (attacks::PIN_LINE_BB[ksq][from] & sq_bb(to)) != 0;
        }
        return true;
    }

    bool gives_check(Move m) const {
        Color us = stm, them = ~stm;
        int eksq = king_sq[them];
        int from = move_from(m);
        int to = move_to(m);
        uint16_t fl = move_flags(m);
        PieceType pt = move_is_promo(m) ? move_promo_piece(m) : piece_on[from];
        Bitboard tb = sq_bb(to);

        // Direct check check
        switch (pt) {
            case PAWN:   if (attacks::PAWN_ATTACKS[them][eksq] & tb) return true; break;
            case KNIGHT: if (attacks::KNIGHT_ATTACKS[eksq] & tb) return true; break;
            case BISHOP: if (attacks::bishop_attacks(eksq, occ) & tb) return true; break;
            case ROOK:   if (attacks::rook_attacks(eksq, occ) & tb) return true; break;
            case QUEEN:  if (attacks::queen_attacks(eksq, occ) & tb) return true; break;
            default: break;
        }

        // Special moves or potential discovered check (from aligned with enemy king)
        if (fl == MF_KING_CASTLE || fl == MF_QUEEN_CASTLE) {
            int r_from = (fl == MF_KING_CASTLE) ? ((us == WHITE) ? 7 : 63) : ((us == WHITE) ? 0 : 56);
            int r_to   = (fl == MF_KING_CASTLE) ? ((us == WHITE) ? 5 : 61) : ((us == WHITE) ? 3 : 59);
            Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(r_from)) | tb | sq_bb(r_to);
            return (attacks::rook_attacks(eksq, occ_after) & sq_bb(r_to)) != 0;
        }
        if (fl == MF_EP_CAPTURE) {
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            Bitboard occ_after = (occ ^ sq_bb(from) ^ sq_bb(cap_sq)) | tb;
            return (attacks::rook_attacks(eksq, occ_after) & pieces(ROOK, QUEEN, us)) ||
                   (attacks::bishop_attacks(eksq, occ_after) & pieces(BISHOP, QUEEN, us));
        }
        if ((attacks::ROOK_PSEUDO[eksq] | attacks::BISHOP_PSEUDO[eksq]) & sq_bb(from)) {
            Bitboard occ_after = (occ ^ sq_bb(from)) | tb;
            Bitboard rq = pieces(ROOK, QUEEN, us);
            Bitboard bq = pieces(BISHOP, QUEEN, us);
            if (piece_on[from] == ROOK || piece_on[from] == QUEEN) rq ^= sq_bb(from);
            if (piece_on[from] == BISHOP || piece_on[from] == QUEEN) bq ^= sq_bb(from);
            if (pt == ROOK || pt == QUEEN) rq |= tb;
            if (pt == BISHOP || pt == QUEEN) bq |= tb;
            return (attacks::rook_attacks(eksq, occ_after) & rq) ||
                   (attacks::bishop_attacks(eksq, occ_after) & bq);
        }
        return false;
    }

    // Static Exchange Evaluation: returns true if SEE(m) >= threshold.
    //
    // Adapted from Stockfish's Position::see_ge (swap-off loop, parity toggle and king-capture handling), with
    // en-passant and promotion handling added and Stockfish's pinned-attacker filter left out. Stockfish is:
    //   Copyright (C) 2004-2026 The Stockfish developers (see https://github.com/official-stockfish/Stockfish)
    //   Free software under the GNU General Public License, version 3 or (at your option) any later version.
    bool see_ge(Move m, int threshold) const {
        static constexpr int SEE_VAL[7] = {0, 100, 320, 330, 500, 900, 20000};
        uint16_t fl = move_flags(m);
        if (fl == MF_KING_CASTLE || fl == MF_QUEEN_CASTLE) return 0 >= threshold;

        int from = move_from(m);
        int to = move_to(m);
        PieceType promo = move_promo_piece(m);

        int gain = (fl == MF_EP_CAPTURE) ? SEE_VAL[PAWN] : SEE_VAL[piece_on[to]];
        if (promo != NO_PIECE) gain += SEE_VAL[promo] - SEE_VAL[PAWN];

        int swap = gain - threshold;
        if (swap < 0) return false;

        PieceType next_victim = (promo != NO_PIECE) ? promo : piece_on[from];
        swap = SEE_VAL[next_victim] - swap;
        if (swap <= 0) return true;

        Bitboard occ_see = (occ ^ sq_bb(from)) & ~sq_bb(to);
        if (fl == MF_EP_CAPTURE) {
            int cap_sq = (stm == WHITE) ? (to - 8) : (to + 8);
            occ_see &= ~sq_bb(cap_sq);
        }

        Bitboard diag = by_type[BISHOP] | by_type[QUEEN];
        Bitboard orth = by_type[ROOK]   | by_type[QUEEN];
        Bitboard attackers = ((attacks::PAWN_ATTACKS[BLACK][to] & pieces(PAWN, WHITE)) |
                              (attacks::PAWN_ATTACKS[WHITE][to] & pieces(PAWN, BLACK)) |
                              (attacks::KNIGHT_ATTACKS[to] & by_type[KNIGHT]) |
                              (attacks::KING_ATTACKS[to] & by_type[KING]) |
                              (attacks::bishop_attacks(to, occ_see) & diag) |
                              (attacks::rook_attacks(to, occ_see) & orth)) & occ_see;

        int res = 1;
        Color side = stm;
        while (true) {
            side = ~side;
            attackers &= occ_see;
            Bitboard my_att = attackers & by_color[side];
            if (!my_att) break;

            res ^= 1;
            Bitboard bb;
            if ((bb = my_att & by_type[PAWN])) {
                if ((swap = SEE_VAL[PAWN] - swap) < res) break;
                occ_see ^= sq_bb(ctzll(bb));
                attackers |= attacks::bishop_attacks(to, occ_see) & diag;
            } else if ((bb = my_att & by_type[KNIGHT])) {
                if ((swap = SEE_VAL[KNIGHT] - swap) < res) break;
                occ_see ^= sq_bb(ctzll(bb));
            } else if ((bb = my_att & by_type[BISHOP])) {
                if ((swap = SEE_VAL[BISHOP] - swap) < res) break;
                occ_see ^= sq_bb(ctzll(bb));
                attackers |= attacks::bishop_attacks(to, occ_see) & diag;
            } else if ((bb = my_att & by_type[ROOK])) {
                if ((swap = SEE_VAL[ROOK] - swap) < res) break;
                occ_see ^= sq_bb(ctzll(bb));
                attackers |= attacks::rook_attacks(to, occ_see) & orth;
            } else if ((bb = my_att & by_type[QUEEN])) {
                if ((swap = SEE_VAL[QUEEN] - swap) < res) break;
                occ_see ^= sq_bb(ctzll(bb));
                attackers |= (attacks::bishop_attacks(to, occ_see) & diag) |
                             (attacks::rook_attacks(to, occ_see) & orth);
            } else {
                // King capture: legal only if opponent has no remaining attacker on 'to'
                return (attackers & ~by_color[side]) ? (res ^ 1) != 0 : (res != 0);
            }
        }
        return res != 0;
    }

    // ------------------------------------------------------------------
    // UCI & SAN formatting / parsing
    // ------------------------------------------------------------------
    static std::string move_to_uci(Move m) {
        if (m == MOVE_NONE) return "0000";
        int from = move_from(m), to = move_to(m);
        std::string s;
        s += char('a' + (from & 7));
        s += char('1' + (from >> 3));
        s += char('a' + (to & 7));
        s += char('1' + (to >> 3));
        if (move_is_promo(m)) {
            const char pchars[] = " nbrq";
            s += pchars[move_promo_piece(m) - PAWN];
        }
        return s;
    }

    Move parse_uci(const std::string& uci_in) const {
        if (uci_in.size() < 4) return MOVE_NONE;
        // Accept "e7e8Q" as well as "e7e8q": some GUIs send uppercase promotion pieces.
        std::string uci = uci_in;
        for (char& ch : uci) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        MoveList list;
        generate_legal(list);
        for (Move m : list) {
            if (move_to_uci(m) == uci) return m;
        }
        return MOVE_NONE;
    }

    std::string move_to_san(Move m) {
        if (m == MOVE_NONE) return "0000";
        uint16_t fl = move_flags(m);
        std::string san;
        if (fl == MF_KING_CASTLE) {
            san = "O-O";
        } else if (fl == MF_QUEEN_CASTLE) {
            san = "O-O-O";
        } else {
            int from = move_from(m), to = move_to(m);
            PieceType pt = piece_on[from];
            bool cap = move_is_capture(m);
            if (pt == PAWN) {
                if (cap) san += char('a' + (from & 7));
            } else {
                const char* pchars = "  NBRQK";
                san += pchars[pt];
                // Disambiguate if another legal move of same piece type lands on 'to'
                MoveList list;
                generate_legal(list);
                bool ambig = false, same_file = false, same_rank = false;
                for (Move o : list) {
                    if (o != m && move_to(o) == to && piece_on[move_from(o)] == pt) {
                        ambig = true;
                        if ((move_from(o) & 7) == (from & 7)) same_file = true;
                        if ((move_from(o) >> 3) == (from >> 3)) same_rank = true;
                    }
                }
                if (ambig) {
                    if (!same_file) san += char('a' + (from & 7));
                    else if (!same_rank) san += char('1' + (from >> 3));
                    else {
                        san += char('a' + (from & 7));
                        san += char('1' + (from >> 3));
                    }
                }
            }
            if (cap) san += 'x';
            san += char('a' + (to & 7));
            san += char('1' + (to >> 3));
            if (move_is_promo(m)) {
                const char* pchars = "  NBRQK";
                san += '=';
                san += pchars[move_promo_piece(m)];
            }
        }
        make_move(m);
        if (in_check()) {
            MoveList replies;
            generate_legal(replies);
            san += (replies.count == 0) ? '#' : '+';
        }
        unmake_move(m);
        return san;
    }

    Move parse_san(const std::string& raw) const {
        std::string s = raw;
        while (!s.empty() && (s.back() == '+' || s.back() == '#' || s.back() == '!' || s.back() == '?'))
            s.pop_back();
        if (s.empty()) return MOVE_NONE;

        MoveList list;
        generate_legal(list);

        if (s == "O-O" || s == "0-0") {
            for (Move m : list) if (move_flags(m) == MF_KING_CASTLE) return m;
            return MOVE_NONE;
        }
        if (s == "O-O-O" || s == "0-0-0") {
            for (Move m : list) if (move_flags(m) == MF_QUEEN_CASTLE) return m;
            return MOVE_NONE;
        }

        PieceType promo = NO_PIECE;
        size_t eq = s.find('=');
        if (eq != std::string::npos && eq + 1 < s.size()) {
            switch (std::toupper(static_cast<unsigned char>(s[eq + 1]))) {
                case 'Q': promo = QUEEN; break;
                case 'R': promo = ROOK; break;
                case 'B': promo = BISHOP; break;
                case 'N': promo = KNIGHT; break;
            }
            s = s.substr(0, eq);
        } else if (s.size() >= 3 && std::isalpha(static_cast<unsigned char>(s.back())) &&
                   std::isupper(static_cast<unsigned char>(s.back()))) {
            // Handle e8Q style without '='
            switch (s.back()) {
                case 'Q': promo = QUEEN; break;
                case 'R': promo = ROOK; break;
                case 'B': promo = BISHOP; break;
                case 'N': promo = KNIGHT; break;
            }
            if (promo != NO_PIECE) s.pop_back();
        }

        if (s.size() < 2) return MOVE_NONE;
        int to_f = s[s.size() - 2] - 'a';
        int to_r = s[s.size() - 1] - '1';
        if (to_f < 0 || to_f > 7 || to_r < 0 || to_r > 7) return MOVE_NONE;
        int to = (to_r << 3) | to_f;

        PieceType pt = PAWN;
        size_t idx = 0;
        if (std::isupper(static_cast<unsigned char>(s[0]))) {
            switch (s[0]) {
                case 'N': pt = KNIGHT; break;
                case 'B': pt = BISHOP; break;
                case 'R': pt = ROOK; break;
                case 'Q': pt = QUEEN; break;
                case 'K': pt = KING; break;
                default: return MOVE_NONE;
            }
            idx = 1;
        }

        int req_f = -1, req_r = -1;
        for (size_t i = idx; i < s.size() - 2; ++i) {
            if (s[i] == 'x') continue;
            if (s[i] >= 'a' && s[i] <= 'h') req_f = s[i] - 'a';
            else if (s[i] >= '1' && s[i] <= '8') req_r = s[i] - '1';
        }

        for (Move m : list) {
            if (move_to(m) != to) continue;
            if (move_is_castling(m)) continue;
            int from = move_from(m);
            if (piece_on[from] != pt) continue;
            if (move_promo_piece(m) != promo) continue;
            if (req_f >= 0 && (from & 7) != req_f) continue;
            if (req_r >= 0 && (from >> 3) != req_r) continue;
            return m;
        }
        return MOVE_NONE;
    }

    // Standard Perft (with optional bulk-counting at depth 1; both exact!)
    uint64_t perft(int depth) {
        if (depth <= 0) return 1ULL;
        MoveList list;
        generate_legal(list);
        if (depth == 1) return static_cast<uint64_t>(list.count);
        uint64_t nodes = 0;
        for (int i = 0; i < list.count; ++i) {
            make_move(list.moves[i]);
            nodes += perft(depth - 1);
            unmake_move(list.moves[i]);
        }
        return nodes;
    }
};

} // namespace skyfury
