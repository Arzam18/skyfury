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
#include "eval.h"
#include "nnue.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <vector>

namespace skyfury {

enum TTFlag : uint8_t {
    TT_NONE  = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

// Compact 8-byte TT entry: 4 entries per 32-byte cluster (2x capacity per MB, depth-preferred buckets!)
struct TTEntry {
    uint16_t key16 = 0;   // upper 16 bits of Zobrist key
    int16_t  score = 0;   // packed score (mates mapped to +-30000)
    Move     move = MOVE_NONE;
    int8_t   depth = 0;   // search depth (0 for qsearch)
    uint8_t  flag_gen = 0;// low 2 bits = TTFlag, high 6 bits = generation (1..63, 0 = empty)
};
static_assert(sizeof(TTEntry) == 8, "TTEntry must be 8 bytes");

struct alignas(32) TTCluster {
    TTEntry entries[4];
};
static_assert(sizeof(TTCluster) == 32, "TTCluster must be 32 bytes");

inline int16_t pack_tt_score(int s, int ply) {
    if (s > MATE_BOUND)  return static_cast<int16_t>(30000 - (MATE_SCORE - (s + ply)));
    if (s < -MATE_BOUND) return static_cast<int16_t>(-30000 + (MATE_SCORE + (s - ply)));
    return static_cast<int16_t>(std::clamp(s, -29000, 29000));
}

inline int unpack_tt_score(int16_t s, int ply) {
    if (s > 29000)  return MATE_SCORE - (30000 - s) - ply;
    if (s < -29000) return -MATE_SCORE + (30000 + s) + ply;
    return static_cast<int>(s);
}

class TranspositionTable {
    std::vector<TTCluster> table;
    size_t mask = 0;
    uint8_t gen = 1;

public:
    explicit TranspositionTable(size_t mb = 64) { resize_mb(mb); }

    void resize_mb(size_t mb) {
        if (mb < 1) mb = 1;
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t n = 1ULL;
        while ((n << 1) * sizeof(TTCluster) <= bytes) n <<= 1;
        // Build the new table first (if allocation throws, the old table stays usable), then swap so shrinking
        // really returns memory (vector::assign keeps the old capacity).
        std::vector<TTCluster> fresh(n, TTCluster{});
        table.swap(fresh);
        mask = n - 1;
        gen = 1;
    }

    // O(1) clear via generation increment (full zeroing only every 63 clears)
    inline void clear() {
        ++gen;
        if (gen >= 64) {
            std::fill(table.begin(), table.end(), TTCluster{});
            gen = 1;
        }
    }

    inline void prefetch(uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&table[key & mask]);
#endif
    }

    inline const TTEntry* probe(uint64_t key) const {
        const TTCluster& c = table[key & mask];
        uint16_t k16 = static_cast<uint16_t>(key >> 48);
        for (int i = 0; i < 4; ++i) {
            const TTEntry& e = c.entries[i];
            if ((e.flag_gen >> 2) == gen && e.key16 == k16) return &e;
        }
        return nullptr;
    }

    inline void store(uint64_t key, int depth, TTFlag flag, int16_t packed_score, Move move) {
        TTCluster& c = table[key & mask];
        uint16_t k16 = static_cast<uint16_t>(key >> 48);
        int8_t d8 = static_cast<int8_t>(std::clamp(depth, 0, 127));

        TTEntry* victim = &c.entries[0];
        int worst_val = 1000000;
        for (int i = 0; i < 4; ++i) {
            TTEntry& e = c.entries[i];
            uint8_t eg = e.flag_gen >> 2;
            if (eg == gen && e.key16 == k16) {
                // Same position: preserve existing move if we have none; don't downgrade deep exact with shallow bound
                if (move != MOVE_NONE) e.move = move;
                if (flag == TT_EXACT || d8 + 3 >= e.depth) {
                    e.score = packed_score;
                    e.depth = d8;
                    e.flag_gen = static_cast<uint8_t>((gen << 2) | (flag & 3));
                }
                return;
            }
            // Prefer replacing empty/stale-generation entries first, then shallowest entry
            int val = (eg == gen ? 0 : -256) + int(e.depth);
            if (val < worst_val) {
                worst_val = val;
                victim = &e;
            }
        }
        victim->key16 = k16;
        victim->score = packed_score;
        victim->move = move;
        victim->depth = d8;
        victim->flag_gen = static_cast<uint8_t>((gen << 2) | (flag & 3));
    }
};

struct SearchLimits {
    int movetime_ms = -1;
    int wtime_ms = -1;
    int btime_ms = -1;
    int winc_ms = 0;
    int binc_ms = 0;
    int max_depth = 64;
    uint64_t max_nodes = 0;     // Hard node limit (stops mid-search once depth > 1)
    uint64_t soft_nodes = 0;    // Soft node limit (stops after finishing current depth)
    int movestogo = 0;          // UCI movestogo (0 = sudden death / increment time control)
    bool infinite = false;
    bool depth_limited = false; // UCI "go depth N": search to N without the 5 s default clock (max_depth alone
                                // cannot say this, since its default doubles as "no depth limit")
    bool strict_nodes = false;  // UCI "go nodes N": enforce max_nodes from the first iteration
    std::vector<Move> searchmoves; // UCI "go searchmoves": restrict the root to these moves (empty = all)
};

using InfoCallback = std::function<void(int depth, int score, uint64_t nodes, double elapsed_s, const std::vector<Move>& pv)>;

struct LmrTable {
    int r[64][64]{};
    LmrTable() {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                r[d][m] = static_cast<int>(0.75 + std::log(double(d)) * std::log(double(m)) / 2.25);
            }
        }
    }
};

inline const LmrTable& get_lmr_table() {
    static const LmrTable tbl;
    return tbl;
}

class Engine {
public:
    struct SearchStack {
        int static_eval = 0;
        Move move = MOVE_NONE;
    };

    static constexpr size_t CORR_HIST_SIZE = 16384;
    static constexpr int    CORR_MAX_ENTRY = 1024;
    static constexpr int    CORR_DIV       = 16; // +-64 cp max pawn correction (negamax pruning/LMP/improving only)

    Personality pers;
    const NNUEWeights* net = nullptr;
    NNUEEvaluator nnue;
    TranspositionTable tt;
    int history[2][64][64]{};
    Move killers[MAX_PLY + 2][2]{};
    Move countermoves[2][64][64]{};
    int16_t pawn_corr[2][CORR_HIST_SIZE]{};
    SearchStack ss[MAX_PLY + 4]{};
    bool use_pawn_corr = false; // UCI option UsePawnCorrHist (default off: measured neutral at equal time)

    Color color = NO_COLOR;
    std::atomic<bool> stop_flag{false};
    bool aborted = false;
    int current_root_depth = 1;

    uint64_t nodes = 0;
    uint64_t max_nodes_limit = 0;
    std::chrono::steady_clock::time_point start_tp;
    double hard_budget_s = 1e9;
    bool use_time_limit = false;
    uint64_t poll_mask = 1023;

    bool strict_node_limit = false;
    int move_overhead_ms = 10;      // UCI Move Overhead: extra time held back per move for GUI/network lag
    // Static-eval cache (found by Gemini 4 Neon): 64K x 8 bytes = 512 KB, L2-resident. Each slot holds the top 48
    // key bits + a 16-bit score; with the 16-bit slot index that is the full 64-bit key, so a hit returns exactly the
    // same evaluation. Cleared whenever the evaluation function can change (new game, net, options, side).
    static constexpr size_t EVAL_CACHE_SIZE = size_t(1) << 16;
    std::vector<uint64_t> eval_cache = std::vector<uint64_t>(EVAL_CACHE_SIZE, 0);
    bool use_eval_cache = true;     // UCI EvalCache
    inline void clear_eval_cache() { std::fill(eval_cache.begin(), eval_cache.end(), 0); }

    bool draw_aware = false;        // v2.0 experiment (UCI DrawAware): learned draw-probability contempt
    bool sacrifice_search = false;  // v2.0 experiment (UCI SacrificeSearch): losing captures ordered among quiets,
                                    // pawn levers exempt from shallow SEE pruning
    int draw_weight = 100;          // UCI DrawWeight: DrawAware penalty in percent of Contempt

    // A pawn "lever": a pawn capture, or a pawn move whose destination attacks an enemy pawn (a break).
    inline bool is_pawn_lever(const Board& b, Move m) const {
        if (b.piece_on[move_from(m)] != PAWN) return false;
        if (move_is_capture(m)) return true;
        return (attacks::PAWN_ATTACKS[b.stm][move_to(m)] & b.pieces(PAWN, Color(b.stm ^ 1))) != 0;
    }
    std::vector<Move> root_allow;   // non-empty: only these root moves may be searched (UCI searchmoves)
    inline bool root_allowed(Move m) const {
        return root_allow.empty() || std::find(root_allow.begin(), root_allow.end(), m) != root_allow.end();
    }
    Move root_best = MOVE_NONE;
    int root_score = 0;
    int last_score = 0;
    int nnue_tempo = 10;         // side-to-move bonus added to NNUE evals (0 for neutral teacher searches)
    // Adaptive time management state (Stockfish-style)
    bool adaptive_time = false;
    double optimum_s = 0.0;
    int prev_move_score = 0;
    bool have_prev_move_score = false;
    Move completed_best = MOVE_NONE; // best move of the last fully completed iteration
    int completed_score = 0;         // score of the last fully completed iteration
    int completed_depth = 0;

    explicit Engine(const Personality& p = make_aggressive_personality(),
                    const NNUEWeights* weights = nullptr,
                    size_t tt_mb = 64)
        : pers(p), net(weights), tt(tt_mb) {
        nnue.bind(weights);
        clear_history();
    }

    void set_net(const NNUEWeights* weights) {
        net = weights;
        nnue.bind(weights);
        tt.clear();
        clear_eval_cache();
    }

    void clear_history() {
        std::memset(history, 0, sizeof(history));
        std::memset(killers, 0, sizeof(killers));
        std::memset(countermoves, 0, sizeof(countermoves));
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
    }

    void new_game() {
        have_prev_move_score = false;
        tt.clear();
        clear_history();
        nnue.invalidate_finny();
        clear_eval_cache();
        color = NO_COLOR;
    }

    inline double elapsed_seconds() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(now - start_tp).count();
    }

    inline void check_abort() {
        // An explicit UCI node limit applies from the very first node (think() keeps a legal fallback move).
        if (max_nodes_limit > 0 && nodes >= max_nodes_limit && (current_root_depth > 1 || strict_node_limit)) {
            aborted = true;
            return;
        }
        // Clock searches have a legal fallback even if depth one runs out of time.
        if (current_root_depth <= 1 && !adaptive_time) return;
        if ((nodes & poll_mask) == 0 || nodes == 1) {
            if (stop_flag.load(std::memory_order_relaxed)) {
                aborted = true;
                return;
            }
            if (use_time_limit && elapsed_seconds() >= hard_budget_s) {
                aborted = true;
                return;
            }
        }
    }

    inline int draw_score(const Board& b) const {
        return (b.stm == color) ? -pers.contempt : pers.contempt;
    }

    // Evaluate board from side-to-move's perspective (centipawns)
    inline int evaluate(const Board& b) {
        if (net == nullptr || !use_eval_cache) return evaluate_uncached(b);
        const uint64_t tag = b.key & 0xFFFFFFFFFFFF0000ULL;
        uint64_t& slot = eval_cache[b.key & (EVAL_CACHE_SIZE - 1)];
        if (tag != 0 && (slot & 0xFFFFFFFFFFFF0000ULL) == tag)
            return static_cast<int>(static_cast<int16_t>(slot & 0xFFFFu));
        const int sc = evaluate_uncached(b);
        if (sc >= -32767 && sc <= 32767)
            slot = tag | static_cast<uint16_t>(static_cast<int16_t>(sc));
        return sc;
    }

    inline int evaluate_uncached(const Board& b) {
        if (net != nullptr) {
            if (pers.nnue_aggression <= 0.0) {
                if (draw_aware && net->has_draw_head) {
                    float z = 0.0f;
                    float logit = nnue.evaluate_logit(b, nullptr, nullptr, &z);
                    // Learned contempt: Skyfury's own score drops by Contempt x P(draw), where
                    // P(draw) = 2 min(E, 1-E) sigmoid(z); a certain draw costs what an actual repetition costs.
                    float e = 1.0f / (1.0f + std::exp(-logit));
                    float d = 2.0f * std::min(e, 1.0f - e) / (1.0f + std::exp(-z));
                    int penalty = static_cast<int>(pers.contempt * d * draw_weight / 100);
                    int cp = static_cast<int>(NNUE_CP_SCALE * logit) + nnue_tempo;
                    return (b.stm == color) ? cp - penalty : cp + penalty;
                }
                float logit = nnue.evaluate_logit(b);
                return static_cast<int>(NNUE_CP_SCALE * logit) + nnue_tempo;
            }
            float att_us = 0.0f, att_them = 0.0f;
            float logit = nnue.evaluate_logit(b, &att_us, &att_them);
            double att_eng = 0.0, att_opp = 0.0;
            if (net->has_att_head) {
                att_eng = (b.stm == color) ? att_us : att_them;
                att_opp = (b.stm == color) ? att_them : att_us;
            } else {
                int npm = popcount(b.by_type[KNIGHT]) + popcount(b.by_type[BISHOP])
                        + 2 * popcount(b.by_type[ROOK]) + 4 * popcount(b.by_type[QUEEN]);
                double mg = std::min(npm, 24) / 24.0;
                att_eng = compute_king_attack_only(b, color, mg);
                att_opp = compute_king_attack_only(b, ~color, mg);
            }
            int own_pawns  = popcount(b.pieces(PAWN, color));
            int own_queens = popcount(b.pieces(QUEEN, color));
            double asym_eng = (pers.aggression - 1.0) * att_eng
                            - (pers.caution - 1.0) * att_opp
                            + (pers.own_pawn - 100) * own_pawns
                            + (pers.own_queen - 900) * own_queens;
            double asym_stm = (b.stm == color) ? asym_eng : -asym_eng;
            return static_cast<int>(NNUE_CP_SCALE * logit + pers.nnue_aggression * asym_stm) + nnue_tempo;
        }
        return evaluate_hand(b, pers, color);
    }

    inline void push_board_move(Board& b, Move m) {
        if (net != nullptr) {
            DirtyPiece dp;
            b.make_move(m, &dp);
            nnue.push_move(dp, b.king_sq[WHITE], b.king_sq[BLACK]);
        } else {
            b.make_move(m, nullptr);
        }
    }

    inline void pop_board_move(Board& b, Move m) {
        b.unmake_move(m);
        if (net != nullptr) nnue.pop();
    }

    inline void push_board_null(Board& b) {
        b.make_null_move();
        if (net != nullptr) nnue.push_null();
    }

    inline void pop_board_null(Board& b) {
        b.unmake_null_move();
        if (net != nullptr) nnue.pop();
    }

    inline int correct_eval(const Board& b, int raw_eval) const {
        if (!use_pawn_corr || std::abs(raw_eval) >= MATE_BOUND) return raw_eval;
        int corr = pawn_corr[b.stm][b.pawn_key & (CORR_HIST_SIZE - 1)] / CORR_DIV;
        return std::clamp(raw_eval + corr, -MATE_BOUND + 1, MATE_BOUND - 1);
    }

    inline void update_pawn_corr(const Board& b, int depth, int best, int corrected_eval) {
        if (!use_pawn_corr) return;
        int bonus = std::clamp(((best - corrected_eval) * depth) / 8, -CORR_MAX_ENTRY / 4, CORR_MAX_ENTRY / 4);
        int16_t& slot = pawn_corr[b.stm][b.pawn_key & (CORR_HIST_SIZE - 1)];
        slot = static_cast<int16_t>(int(slot) + bonus - (int(slot) * std::abs(bonus)) / CORR_MAX_ENTRY);
    }

    static inline void update_history(int& h, int bonus) {
        int clamped = std::clamp(bonus, -16384, 16384);
        h += clamped - (h * std::abs(clamped)) / 16384;
    }

    // Score moves for alpha-beta ordering (SEE splits good vs losing captures; killers + countermove + gravity history)
    inline void score_moves(const Board& b, const MoveList& list, int scores[256],
                            Move tt_move, Move counter, int ply) const {
        Move k0 = (ply < MAX_PLY) ? killers[ply][0] : MOVE_NONE;
        Move k1 = (ply < MAX_PLY) ? killers[ply][1] : MOVE_NONE;
        Color turn = b.stm;
        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];
            if (m == tt_move) {
                scores[i] = 10000000;
            } else if (move_is_capture(m)) {
                PieceType victim = b.piece_on[move_to(m)];
                if (victim == NO_PIECE) victim = PAWN; // en passant
                PieceType attacker = b.piece_on[move_from(m)];
                int mvv = 10 * PIECE_VAL[victim] - PIECE_VAL[attacker] / 10;
                if (b.see_ge(m, 0))
                    scores[i] = 1000000 + mvv;
                else
                    scores[i] = sacrifice_search ? mvv : (-1000000 + mvv);   // among quiets vs. at the bottom
            } else if (move_is_promo(m)) {
                scores[i] = (move_promo_piece(m) == QUEEN) ? 950000 : 850000;
            } else if (m == k0) {
                scores[i] = 800000;
            } else if (m == k1) {
                scores[i] = 790000;
            } else if (m == counter && counter != MOVE_NONE) {
                scores[i] = 780000;
            } else {
                scores[i] = history[turn][move_from(m)][move_to(m)];
            }
        }
    }

    // O(1)-swap incremental selection pick
    static inline Move pick_best_move(Move* moves, int* scores, int idx, int count) {
        int best_i = idx;
        int best_sc = scores[idx];
        for (int j = idx + 1; j < count; ++j) {
            if (scores[j] > best_sc) {
                best_sc = scores[j];
                best_i = j;
            }
        }
        if (best_i != idx) {
            std::swap(moves[idx], moves[best_i]);
            std::swap(scores[idx], scores[best_i]);
        }
        return moves[idx];
    }

    int qsearch(Board& b, int alpha, int beta, int ply, int qply) {
        ++nodes;
        check_abort();
        if (aborted) return 0;

        if (ply >= MAX_PLY - 1) return evaluate(b);

        bool pv_node = (beta - alpha > 1);
        uint64_t key = b.key;
        Move tt_move = MOVE_NONE;
        if (const TTEntry* entry = tt.probe(key)) {
            tt_move = entry->move;
            if (!pv_node) {
                int s = unpack_tt_score(entry->score, ply);
                uint8_t fl = entry->flag_gen & 3;
                if (fl == TT_EXACT || (fl == TT_LOWER && s >= beta) || (fl == TT_UPPER && s <= alpha)) {
                    return s;
                }
            }
        }

        int orig_alpha = alpha;
        bool in_chk = b.in_check();
        MoveList list;
        int best = -INF_SCORE;
        Move best_move = MOVE_NONE;
        int stand = 0;
        bool has_stand = false;

        if (in_chk) {
            b.generate_legal(list);
            if (list.count == 0) return -MATE_SCORE + ply;
            if (qply > 10) return evaluate(b);
        } else {
            stand = evaluate(b);
            if (stand >= beta || qply > 8) return stand;
            if (stand > alpha) alpha = stand;
            best = stand;
            has_stand = true;

            b.generate_qsearch_tactical(list);
            if (pers.quiet_checks && qply == 0 && b.stm == color) {
                b.append_quiet_checks(list);
            }
        }

        Move filtered[256];
        int scores[256];
        int n_cand = 0;
        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];
            int sc = 0;
            if (m == tt_move) {
                sc = 100000;
            } else if (move_is_capture(m)) {
                PieceType v_pt = b.piece_on[move_to(m)];
                if (v_pt == NO_PIECE) v_pt = PAWN;
                int victim = PIECE_VAL[v_pt];
                if (has_stand && !move_is_promo(m)) {
                    // NNUE evals (~1.4x classic cp spread) need scaled victim + margin to avoid falsely delta-pruning captures
                    int delta_val = (net != nullptr) ? ((victim * 7) / 5 + 280) : (victim + 200);
                    if (stand + delta_val < alpha) continue;     // delta pruning
                    if (!b.see_ge(m, 0)) continue;               // SEE pruning of losing captures
                }
                sc = 10 * victim - PIECE_VAL[b.piece_on[move_from(m)]] / 10;
            } else {
                sc = move_is_promo(m) ? 9000 : -1;
            }
            filtered[n_cand] = m;
            scores[n_cand] = sc;
            ++n_cand;
        }

        for (int i = 0; i < n_cand; ++i) {
            Move m = pick_best_move(filtered, scores, i, n_cand);
            push_board_move(b, m);
            tt.prefetch(b.key);
            int s = -qsearch(b, -beta, -alpha, ply + 1, qply + 1);
            pop_board_move(b, m);
            if (aborted) return 0;
            if (s > best) {
                best = s;
                best_move = m;
                if (s > alpha) {
                    alpha = s;
                    if (alpha >= beta) break;
                }
            }
        }

        TTFlag flag = (best >= beta) ? TT_LOWER : (best > orig_alpha ? TT_EXACT : TT_UPPER);
        tt.store(key, 0, flag, pack_tt_score(best, ply), (flag == TT_UPPER) ? MOVE_NONE : best_move);
        return best;
    }

    int negamax(Board& b, int depth, int alpha, int beta, int ply, bool null_ok) {
        ++nodes;
        check_abort();
        if (aborted) return 0;

        bool in_chk = b.in_check();
        if (ply >= MAX_PLY - 1) return correct_eval(b, evaluate(b));

        if (ply > 0) {
            if (b.is_repetition(2) || b.is_insufficient_material()) {
                return draw_score(b);
            }
            if (b.halfmove_clock >= 100) {
                if (!in_chk) return draw_score(b);
                MoveList leg;
                b.generate_legal(leg);
                return (leg.count == 0) ? (-MATE_SCORE + ply) : draw_score(b);
            }
        }

        if (in_chk) depth += 1; // check extension
        if (depth <= 0) {
            return qsearch(b, alpha, beta, ply, 0);
        }

        bool pv_node = (beta - alpha > 1);
        uint64_t key = b.key;
        Move tt_move = MOVE_NONE;
        bool tt_hit = false;
        int tt_score = 0;
        uint8_t tt_flag = TT_NONE;

        if (const TTEntry* entry = tt.probe(key)) {
            tt_hit = true;
            tt_move = entry->move;
            tt_score = unpack_tt_score(entry->score, ply);
            tt_flag = entry->flag_gen & 3;
            if (entry->depth >= depth && ply > 0 && !pv_node) {
                if (tt_flag == TT_EXACT || (tt_flag == TT_LOWER && tt_score >= beta) ||
                    (tt_flag == TT_UPPER && tt_score <= alpha)) {
                    return tt_score;
                }
            }
        }

        int raw_eval = 0;
        int corrected_eval = 0;
        int static_eval = 0;
        bool improving = false;
        if (!in_chk) {
            raw_eval = evaluate(b);
            corrected_eval = correct_eval(b, raw_eval);
            static_eval = corrected_eval;
            // Refine static eval with TT bound when consistent
            if (tt_hit && std::abs(tt_score) < MATE_BOUND) {
                if (tt_flag == TT_EXACT ||
                    (tt_flag == TT_LOWER && tt_score > static_eval) ||
                    (tt_flag == TT_UPPER && tt_score < static_eval)) {
                    static_eval = tt_score;
                }
            }
            ss[ply].static_eval = static_eval;
            improving = (ply >= 2 && static_eval > ss[ply - 2].static_eval);
        } else {
            ss[ply].static_eval = (ply >= 2) ? ss[ply - 2].static_eval : 0;
        }

        // Reverse Futility Pruning (Static Null Move Pruning)
        // NNUE search margins scaled ~1.4x to match NNUE centipawn spread (measured +51.6 +/- 17.0 Elo pure neutral)
        if (!pv_node && !in_chk && depth <= 7 && std::abs(beta) < MATE_BOUND) {
            int rfp_unit = (net != nullptr) ? (improving ? 105 : 140) : (improving ? 75 : 100);
            int rfp_margin = rfp_unit * depth;
            if (static_eval - rfp_margin >= beta) {
                return static_eval;
            }
        }

        // Razoring at shallow depth
        int razor_unit = (net != nullptr) ? 420 : 300;
        if (!pv_node && !in_chk && depth <= 2 && std::abs(alpha) < MATE_BOUND &&
            static_eval + razor_unit * depth < alpha) {
            int qs = qsearch(b, alpha, beta, ply, 0);
            if (aborted) return 0;
            if (qs <= alpha) return qs;
        }

        // Adaptive Null-Move Pruning
        if (null_ok && !in_chk && !pv_node && depth >= 3 &&
            b.has_non_pawn_material(b.stm) && static_eval >= beta && std::abs(beta) < MATE_BOUND) {
            int nmp_div = (net != nullptr) ? 280 : 200;
            int R = 3 + depth / 4 + std::min((static_eval - beta) / nmp_div, 3);
            ss[ply].move = MOVE_NONE;
            push_board_null(b);
            tt.prefetch(b.key);
            int s = -negamax(b, std::max(0, depth - 1 - R), -beta, -beta + 1, ply + 1, false);
            pop_board_null(b);
            if (aborted) return 0;
            if (s >= beta) return (s > MATE_BOUND) ? beta : s;
        }

        // Internal Iterative Reduction (IIR) when no TT move is available
        if (depth >= 4 && tt_move == MOVE_NONE) {
            depth -= 1;
        }

        int orig_alpha = alpha;
        int best = -INF_SCORE;
        Move best_move = MOVE_NONE;
        int moves_tried = 0;
        int quiet_tried = 0;
        Move quiets_list[64];
        int n_quiets = 0;

        Move prev_mv = (ply > 0) ? ss[ply - 1].move : MOVE_NONE;
        Move counter = (prev_mv != MOVE_NONE) ? countermoves[b.stm][move_from(prev_mv)][move_to(prev_mv)] : MOVE_NONE;
        Move k0 = (ply < MAX_PLY) ? killers[ply][0] : MOVE_NONE;
        Move k1 = (ply < MAX_PLY) ? killers[ply][1] : MOVE_NONE;
        const auto& lmr = get_lmr_table();

        auto record_beta_cutoff = [&](Move m, bool quiet) {
            if (quiet && ply < MAX_PLY) {
                if (m != killers[ply][0]) {
                    killers[ply][1] = killers[ply][0];
                    killers[ply][0] = m;
                }
                if (prev_mv != MOVE_NONE) {
                    countermoves[b.stm][move_from(prev_mv)][move_to(prev_mv)] = m;
                }
                int bonus = std::min(depth * depth * 16, 1600);
                update_history(history[b.stm][move_from(m)][move_to(m)], bonus);
                for (int q = 0; q < n_quiets; ++q) {
                    Move qm = quiets_list[q];
                    if (qm != m) {
                        update_history(history[b.stm][move_from(qm)][move_to(qm)], -bonus);
                    }
                }
            }
        };

        // Stage 0: Try TT move BEFORE generating all legal moves (skips movegen on ~80% of cut-nodes!)
        Move tried_tt = MOVE_NONE;
        if (tt_move != MOVE_NONE && (ply > 0 || root_allowed(tt_move)) && b.is_pseudo_legal(tt_move) &&
            b.is_legal(tt_move)) {
            tried_tt = tt_move;
            bool quiet = !move_is_capture(tt_move) && !move_is_promo(tt_move);
            ss[ply].move = tt_move;
            push_board_move(b, tt_move);
            tt.prefetch(b.key);
            int s = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
            pop_board_move(b, tt_move);
            if (aborted) return 0;

            moves_tried = 1;
            if (quiet) {
                ++quiet_tried;
                if (n_quiets < 64) quiets_list[n_quiets++] = tt_move;
            }
            best = s;
            best_move = tt_move;
            if (ply == 0) {
                root_best = tt_move;
                root_score = s;
            }
            if (s > alpha) alpha = s;
            if (alpha >= beta) {
                record_beta_cutoff(tt_move, quiet);
                if (!in_chk && quiet && std::abs(best) < MATE_BOUND && best > corrected_eval) {
                    update_pawn_corr(b, depth, best, corrected_eval);
                }
                tt.store(key, depth, TT_LOWER, pack_tt_score(best, ply), best_move);
                return best;
            }
        }

        // Stage 1: Generate remaining legal moves
        MoveList list;
        b.generate_legal(list);
        if (list.count == 0) {
            return in_chk ? (-MATE_SCORE + ply) : draw_score(b);
        }

        int scores[256];
        score_moves(b, list, scores, tried_tt, counter, ply);

        for (int i = 0; i < list.count; ++i) {
            Move m = pick_best_move(list.moves, scores, i, list.count);
            if (m == tried_tt) continue;
            if (ply == 0 && !root_allowed(m)) continue;

            bool quiet = !move_is_capture(m) && !move_is_promo(m);

            // Late Move Pruning, Futility Pruning, and SEE Pruning on non-PV non-checking moves
            // (Check gives_check lazily only when a pruning condition actually fires!)
            if (!pv_node && !in_chk && moves_tried > 0 && best > -MATE_BOUND) {
                bool want_prune = false;
                if (quiet) {
                    int fut_margin = (net != nullptr) ? (170 + 155 * depth) : (120 + 110 * depth);
                    if (depth <= 5 && quiet_tried >= (3 + depth * depth) / (2 - improving)) {
                        want_prune = true;
                    } else if (depth <= 5 && static_eval + fut_margin <= alpha) {
                        want_prune = true;
                    }
                }
                if (!want_prune && depth <= 6 && !(sacrifice_search && is_pawn_lever(b, m)) &&
                    !b.see_ge(m, quiet ? -65 * depth : -95 * depth)) {
                    want_prune = true;
                }
                if (want_prune && !b.gives_check(m)) {
                    continue;
                }
            }

            ss[ply].move = m;
            push_board_move(b, m);
            tt.prefetch(b.key);
            bool gives_chk = b.in_check();
            int s = 0;
            if (moves_tried == 0) {
                s = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                int red = 0;
                if (moves_tried >= 2 && depth >= 3 && quiet && !in_chk && !gives_chk) {
                    red = lmr.r[std::min(depth, 63)][std::min(moves_tried, 63)];
                    if (!pv_node && !improving) red += 1;
                    if (m == k0 || m == k1 || m == counter) red -= 1;
                    red -= history[b.stm ^ 1][move_from(m)][move_to(m)] / 4096;
                    red = std::clamp(red, 0, depth - 2);
                }
                s = -negamax(b, depth - 1 - red, -alpha - 1, -alpha, ply + 1, true);
                if (!aborted && s > alpha && red > 0) {
                    s = -negamax(b, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if (!aborted && s > alpha && s < beta) {
                    s = -negamax(b, depth - 1, -beta, -alpha, ply + 1, true);
                }
            }
            pop_board_move(b, m);

            if (aborted) return 0;

            ++moves_tried;
            if (quiet) {
                ++quiet_tried;
                if (n_quiets < 64) quiets_list[n_quiets++] = m;
            }

            if (s > best) {
                best = s;
                best_move = m;
                if (ply == 0) {
                    root_best = m;
                    root_score = s;
                }
            }
            if (s > alpha) alpha = s;
            if (alpha >= beta) {
                record_beta_cutoff(m, quiet);
                break;
            }
        }

        TTFlag flag = (best >= beta) ? TT_LOWER : (best <= orig_alpha) ? TT_UPPER : TT_EXACT;
        if (!in_chk && std::abs(best) < MATE_BOUND) {
            bool best_quiet = (best_move == MOVE_NONE) || (!move_is_capture(best_move) && !move_is_promo(best_move));
            bool compat = (flag == TT_EXACT)
                       || (flag == TT_LOWER && best > corrected_eval)
                       || (flag == TT_UPPER && best < corrected_eval);
            if (best_quiet && compat) {
                update_pawn_corr(b, depth, best, corrected_eval);
            }
        }
        // A root restricted by searchmoves is not this position's true value, so keep it out of the TT.
        if (ply > 0 || root_allow.empty())
            tt.store(key, depth, flag, pack_tt_score(best, ply), (flag == TT_UPPER) ? MOVE_NONE : best_move);
        return best;
    }

    std::vector<Move> extract_pv(Board b, int max_len, Move first = MOVE_NONE) const {
        std::vector<Move> line;
        std::vector<uint64_t> seen;
        // Start from the search's own best move (the root TT entry may be missing, e.g. under searchmoves).
        if (first != MOVE_NONE && b.is_pseudo_legal(first) && b.is_legal(first)) {
            line.push_back(first);
            b.make_move(first);
            seen.push_back(b.key);
        }
        for (int i = static_cast<int>(line.size()); i < std::max(max_len, 1); ++i) {
            const TTEntry* e = tt.probe(b.key);
            if (!e || e->move == MOVE_NONE) break;
            if (!b.is_pseudo_legal(e->move) || !b.is_legal(e->move)) break;
            line.push_back(e->move);
            b.make_move(e->move);
            bool dup = false;
            for (uint64_t k : seen) if (k == b.key) { dup = true; break; }
            if (dup) break;
            seen.push_back(b.key);
        }
        return line;
    }

    Move think(Board& b, const SearchLimits& limits = SearchLimits{}, const InfoCallback& on_info = nullptr) {
        start_tp = std::chrono::steady_clock::now();
        if (color != b.stm) {
            tt.clear(); // eval is asymmetric, so TT and correction history are side-specific
            clear_eval_cache();
            std::memset(pawn_corr, 0, sizeof(pawn_corr));
            color = b.stm;
        }
        // stop_flag is cleared by the caller before the search starts (UCI "go"); clearing it here lost a
        // "stop" that arrived before the worker thread got going. Non-UCI callers never set it.
        aborted = false;
        nodes = 0;
        max_nodes_limit = limits.max_nodes;
        strict_node_limit = limits.strict_nodes;

        std::memset(killers, 0, sizeof(killers));
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history[c][f][t] >>= 1;

        use_time_limit = false;
        adaptive_time = false;
        double soft_budget_s = 1e9;

        if (limits.movetime_ms >= 0) {
            double mt = limits.movetime_ms / 1000.0;
            hard_budget_s = std::max(mt - 0.005, 0.002);
            soft_budget_s = hard_budget_s * 0.55;
            use_time_limit = true;
        } else if (limits.wtime_ms >= 0 || limits.btime_ms >= 0) {
            double t = ((b.stm == WHITE) ? limits.wtime_ms : limits.btime_ms) / 1000.0;
            if (t < 0) t = 60.0; // only the other side's clock was given (UCI parsing clamps given clocks to >= 0)
            t = std::max(0.0, t - move_overhead_ms / 1000.0);
            int inc_ms = (b.stm == WHITE) ? limits.winc_ms : limits.binc_ms;
            double inc = std::max(0, inc_ms) / 1000.0;
            // Reserve 30 ms normally (on tiny clocks at least half, up to 30 ms), and never less than 2% of the clock
            // so GUI/OS latency on a busy tester machine cannot flag us.
            double reserve = std::max(std::clamp(0.5 * t, 0.005, 0.030), 0.02 * t);
            double usable = std::max(0.0, t - reserve);
            int moves = limits.movestogo > 0 ? limits.movestogo : 40;
            double share = usable / moves + inc * (1.0 - 1.0 / moves);
            // Relax the caps near a time control or when increment replenishes the clock, but never plan more than
            // half, or allow more than three quarters, of the remaining clock on one move (with
            // movestogo 1 the uncapped version spent 98.5% of the clock on a single move).
            double soft_fraction = std::min(0.50, std::max(0.20, 1.0 / moves));
            double hard_fraction = std::min(0.75, std::max(0.35, 2.0 / (moves + 1.0)));
            optimum_s = std::min({share, usable, std::max(soft_fraction * usable, inc)});
            hard_budget_s = std::min({5.0 * optimum_s, usable, std::max(hard_fraction * usable, inc)});
            adaptive_time = true;
            use_time_limit = true;
        } else if (limits.infinite || limits.max_nodes > 0 || limits.soft_nodes > 0 || limits.depth_limited ||
                   limits.max_depth < 64) {
            hard_budget_s = 1e9;
            use_time_limit = false;
        } else {
            hard_budget_s = 5.0;
            soft_budget_s = 5.0 * 0.55;
            use_time_limit = true;
        }

        poll_mask = adaptive_time && hard_budget_s < 0.050 ? 63 : 1023;
        MoveList legal;
        b.generate_legal(legal);
        if (legal.count == 0) return MOVE_NONE;

        if (net != nullptr) {
            nnue.reset_root(b);
        }

        // searchmoves: keep only legal requested moves; if none of them is legal, ignore the restriction.
        root_allow.clear();
        for (Move m : limits.searchmoves)
            for (int i = 0; i < legal.count; ++i)
                if (legal.moves[i] == m) { root_allow.push_back(m); break; }

        Move best = root_allow.empty() ? legal.moves[0] : root_allow[0];
        int best_score = evaluate(b); // Safe fallback even if stopped early
        completed_best = best;
        completed_score = best_score;
        completed_depth = 0;

        int max_d = std::min(limits.max_depth, MAX_PLY - 4);
        double best_move_changes = 0.0;   // decayed count of best-move switches between iterations
        int stable_iters = 0;             // consecutive iterations with the same best move
        Move prev_iter_best = MOVE_NONE;
        for (int depth = 1; depth <= max_d; ++depth) {
            current_root_depth = depth;
            if (net != nullptr) nnue.reset_root(b);

            int alpha = -INF_SCORE;
            int beta  =  INF_SCORE;
            int delta = (net != nullptr) ? 42 : 30;
            if (depth >= 5 && std::abs(best_score) < MATE_BOUND) {
                alpha = std::max(-INF_SCORE, best_score - delta);
                beta  = std::min( INF_SCORE, best_score + delta);
            }

            int score = 0;
            bool failed_low = false;
            while (true) {
                root_best = MOVE_NONE;
                score = negamax(b, depth, alpha, beta, 0, true);
                if (aborted) break;
                if (score <= alpha) {
                    failed_low = true;
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-INF_SCORE, score - delta);
                } else if (score >= beta) {
                    beta = std::min(INF_SCORE, score + delta);
                } else {
                    break;
                }
                delta = delta + delta / 2 + ((net != nullptr) ? 20 : 15);
                if (delta > ((net != nullptr) ? 700 : 500)) {
                    alpha = -INF_SCORE;
                    beta  =  INF_SCORE;
                }
            }

            if (aborted) {
                if (root_best != MOVE_NONE && root_score > alpha) {
                    best = root_best;
                    best_score = root_score;
                }
                break;
            }
            best = root_best;
            best_score = score;
            completed_best = best;
            completed_score = score;
            completed_depth = depth;
            if (on_info) {
                on_info(depth, score, nodes, elapsed_seconds(), extract_pv(b, depth, best));
            }
            if (legal.count == 1 || std::abs(score) > MATE_BOUND) break;

            // Track how settled the root decision is.
            best_move_changes *= 0.5;
            if (prev_iter_best != MOVE_NONE && best != prev_iter_best) {
                best_move_changes += 1.0;
                stable_iters = 0;
            } else {
                ++stable_iters;
            }
            prev_iter_best = best;

            if (adaptive_time) {
                // Falling eval: if this move scores worse than our previous move did, think longer.
                double falling = 1.0;
                if (have_prev_move_score && std::abs(score) < MATE_BOUND &&
                    std::abs(prev_move_score) < MATE_BOUND) {
                    double drop = std::clamp(double(prev_move_score - score), -200.0, 200.0);
                    falling = std::clamp(1.0 + 0.004 * drop, 0.65, 1.7);
                }
                // Instability: the best move keeps changing -> think longer.
                double instability = std::min(1.0 + 1.2 * best_move_changes, 2.5);
                // Stability: same best move for many depths -> it's probably obvious, move sooner.
                double stability = (stable_iters >= 6) ? 0.7 : (stable_iters >= 3 ? 0.85 : 1.0);
                if (failed_low) stability = 1.0; // Reconsider an apparently settled move.
                double total = std::min(optimum_s * falling * instability * stability, hard_budget_s);
                // The next depth usually takes ~2x as long as this one, so don't start it past 60%.
                if (depth >= 4 && elapsed_seconds() > total * 0.6) break;
            } else if (use_time_limit && elapsed_seconds() > soft_budget_s) {
                break;
            }
            if (limits.soft_nodes > 0 && nodes >= limits.soft_nodes) break;
            if (limits.soft_nodes == 0 && limits.max_nodes > 0 && nodes >= (limits.max_nodes * 60) / 100) break;
        }
        last_score = best_score;
        if (adaptive_time) {
            prev_move_score = best_score;
            have_prev_move_score = true;
        }
        return best;
    }

    // Score every legal root move from the mover's perspective with isolated full-window
    // iterative deepening (clean TT & history per candidate -> zero order bias, exact completed-iteration
    // scores, never bounds; terminal children handled directly before search).
    int score_root_moves(Board& b, uint64_t nodes_per_move, int margin,
                         std::vector<std::pair<Move, int>>& out,
                         bool reverse_order = false) {
        out.clear();
        if (color != b.stm) {
            tt.clear();
            std::memset(pawn_corr, 0, sizeof(pawn_corr));
            color = b.stm;
        }
        stop_flag.store(false, std::memory_order_relaxed);
        aborted = false;
        use_time_limit = false;
        adaptive_time = false;
        hard_budget_s = 1e9;

        MoveList legal;
        b.generate_legal(legal);
        if (legal.count == 0) return 0;
        if (legal.count == 1) {
            out.push_back({legal.moves[0], 0});
            return 0;
        }
        if (reverse_order) {
            std::reverse(legal.moves, legal.moves + legal.count);
        }

        if (net != nullptr) {
            nnue.reset_root(b);
        }
        ss[0].static_eval = b.in_check() ? 0 : correct_eval(b, evaluate(b));

        const uint64_t soft_cap = std::max<uint64_t>(32, (nodes_per_move * 60) / 100);
        const uint64_t hard_cap = std::max<uint64_t>(nodes_per_move * 2, nodes_per_move + 128);
        constexpr int MAX_OPEN_DEPTH = 5;
        int best_sc = -INF_SCORE;
        std::pair<Move, int> scored[256];

        for (int i = 0; i < legal.count; ++i) {
            Move m = legal.moves[i];
            int move_sc = 0;

            ss[0].move = m;
            push_board_move(b, m);

            // Handle terminal / drawn child positions directly before calling search.
            if (b.is_repetition(2) || b.is_insufficient_material()) {
                move_sc = 0;
            } else {
                MoveList child_legals;
                b.generate_legal(child_legals);
                if (child_legals.count == 0) {
                    move_sc = b.in_check() ? (MATE_SCORE - 1) : 0;
                } else if (b.halfmove_clock >= 100) {
                    move_sc = 0;
                } else {
                    tt.clear();
                    std::memset(killers, 0, sizeof(killers));
                    std::memset(history, 0, sizeof(history));
                    std::memset(countermoves, 0, sizeof(countermoves));
                    nodes = 0;
                    aborted = false;

                    for (int d = 1; d <= MAX_OPEN_DEPTH; ++d) {
                        current_root_depth = (d == 1) ? 1 : (d + 1);
                        max_nodes_limit = (d == 1) ? 0 : hard_cap;
                        int sc = -negamax(b, d, -INF_SCORE, INF_SCORE, 1, true);
                        if (aborted) break;
                        move_sc = sc;
                        if (d >= 2 && nodes >= soft_cap) break;
                    }
                }
            }

            pop_board_move(b, m);

            if (move_sc > best_sc) best_sc = move_sc;
            scored[i] = {m, move_sc};
        }

        int cutoff = (best_sc > -MATE_BOUND + margin + 10) ? (best_sc - margin) : -INF_SCORE;
        out.reserve(legal.count);
        for (int i = 0; i < legal.count; ++i) {
            if (scored[i].second >= cutoff) {
                out.push_back(scored[i]);
            }
        }
        if (out.empty()) {
            out.push_back(scored[0]);
        }
        return best_sc;
    }
};

// Standalone symmetric zero-sum quiescence search for clean tactical teacher labels
inline int symmetric_qsearch(Board& b, int alpha, int beta, int ply = 0, int qply = 0) {
    bool in_chk = b.in_check();
    MoveList list;
    int best = -INF_SCORE;
    int stand = 0;
    bool has_stand = false;

    if (in_chk) {
        b.generate_legal(list);
        if (list.count == 0) return -MATE_SCORE + ply;
        if (qply > 8) return evaluate_symmetric(b);
    } else {
        stand = evaluate_symmetric(b);
        if (stand >= beta || qply > 6) return stand;
        if (stand > alpha) alpha = stand;
        best = stand;
        has_stand = true;
        b.generate_qsearch_tactical(list);
    }

    Move filtered[256];
    int scores[256];
    int n_cand = 0;
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        int sc = 0;
        if (move_is_capture(m)) {
            PieceType v_pt = b.piece_on[move_to(m)];
            if (v_pt == NO_PIECE) v_pt = PAWN;
            int victim = PIECE_VAL[v_pt];
            if (has_stand && !move_is_promo(m) && stand + victim + 200 < alpha) continue;
            sc = 10 * victim - PIECE_VAL[b.piece_on[move_from(m)]] / 10;
        } else {
            sc = move_is_promo(m) ? 9000 : -1;
        }
        filtered[n_cand] = m;
        scores[n_cand] = sc;
        ++n_cand;
    }

    for (int i = 0; i < n_cand; ++i) {
        Move m = Engine::pick_best_move(filtered, scores, i, n_cand);
        b.make_move(m);
        int s = -symmetric_qsearch(b, -beta, -alpha, ply + 1, qply + 1);
        b.unmake_move(m);
        if (s > best) {
            best = s;
            if (s > alpha) {
                alpha = s;
                if (alpha >= beta) break;
            }
        }
    }
    return best;
}

} // namespace skyfury
