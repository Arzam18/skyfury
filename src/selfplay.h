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
#include "search.h"
#include "openings.h"
#include "npz_io.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace skyfury {

enum GameResult : int {
    RES_ONGOING = 0,
    RES_WHITE_WIN = 1,
    RES_BLACK_WIN = 2,
    RES_DRAW = 3
};

inline const char* result_str(GameResult r) {
    switch (r) {
        case RES_WHITE_WIN: return "1-0";
        case RES_BLACK_WIN: return "0-1";
        default:            return "1/2-1/2";
    }
}

// Check terminal game state matching board.is_game_over(claim_draw=True) in python-chess
inline GameResult check_terminal(const Board& b) {
    MoveList legals;
    b.generate_legal(legals);
    if (legals.count == 0) {
        return b.in_check() ? ((b.stm == WHITE) ? RES_BLACK_WIN : RES_WHITE_WIN) : RES_DRAW;
    }
    if (b.halfmove_clock >= 100 || b.is_repetition(3) || b.is_insufficient_material()) {
        return RES_DRAW;
    }
    return RES_ONGOING;
}

inline float shaped_weight(GameResult res, int plies) {
    if (res == RES_DRAW) return 0.6f;
    return (plies <= 100) ? 1.5f : 1.0f;
}

// Symmetric zero-sum teacher evaluation for self-play labelling:
// - If net == nullptr (hand-eval player): runs shallow symmetric search (no +10 tempo, agg=caut=1.35, pawn=100, queen=900)
//   or symmetric_qsearch on quiet positions.
// - If net != nullptr (NNUE player): antisymmetrizes NNUE logit: 0.5 * (logit(stm) - logit(~stm)) * 400
//   so teacher(pos, W) == -teacher(pos, B) identically!
// Frozen neutral teacher (measured: Solid 4k-node search labels at lam = 0 took the net
// from -118 to -3 Elo vs Solid). Independent of who plays the game, so the net cannot just distil itself.
//
// teacher_net == nullptr: hand-eval Solid search (rounds 2-6).
// teacher_net != nullptr: the engine's own NNUE search with a neutral personality (no aggression overlay,
// no contempt, no quiet checks, no tempo bonus) -- the net learns from its own search, which sees
// further than its static eval (self-taught bootstrapping, as in Stockfish/Leela data generation).
struct TeacherLabel {
    int cp = 0;
    Move best = MOVE_NONE;
    bool is_mate = false;
};

inline TeacherLabel neutral_search_teacher(const Board& b, uint64_t label_nodes, const NNUEWeights* teacher_net) {
    thread_local Engine teacher(make_solid_personality(), nullptr, 8);
    thread_local const NNUEWeights* bound_net = nullptr;
    if (bound_net != teacher_net) {
        Personality p = make_solid_personality();
        p.nnue_aggression = 0.0;
        teacher.pers = p;
        teacher.set_net(teacher_net);
        teacher.nnue_tempo = 0;
        bound_net = teacher_net;
    }
    // Clear TT (O(1) gen bump) + history so stale entries/repetitions never leak across positions or games,
    // while keeping the Finny king-bucket cache warm for fast incremental root refreshes within a game.
    teacher.tt.clear();
    teacher.clear_history();
    teacher.color = NO_COLOR;

    // Use soft_nodes (~55% of label_nodes) with a 3x safety hard cap so iterations finish cleanly
    // (eliminates ~28% wasted nodes on aborted mid-iterations while keeping average nodes ~1.0x label_nodes).
    SearchLimits L;
    L.soft_nodes = std::max<uint64_t>(200, (label_nodes * 55) / 100);
    L.max_nodes  = std::max<uint64_t>(label_nodes * 3, label_nodes + 4096);
    Board c = b;
    teacher.think(c, L);
    TeacherLabel out;
    out.is_mate = (std::abs(teacher.completed_score) > MATE_BOUND);
    out.cp      = std::max(-3000, std::min(3000, teacher.completed_score));
    out.best    = teacher.completed_best;
    return out;
}

inline int neutral_search_teacher_cp(const Board& b, uint64_t label_nodes, const NNUEWeights* teacher_net) {
    return neutral_search_teacher(b, label_nodes, teacher_net).cp;
}

inline int compute_symmetric_teacher_cp(Board& b, const NNUEWeights* net, NNUEEvaluator& nnue_eval) {
    if (net == nullptr) {
        int sc = symmetric_qsearch(b, -INF_SCORE, INF_SCORE, 0, 0);
        return std::max(-3000, std::min(3000, sc));
    } else {
        nnue_eval.reset_root(b);
        float l_stm = nnue_eval.evaluate_logit(b);
        b.make_null_move();
        nnue_eval.push_null();
        float l_opp = nnue_eval.evaluate_logit(b);
        nnue_eval.pop();
        b.unmake_null_move();
        float sym_logit = 0.5f * (l_stm - l_opp);
        int cp = static_cast<int>( std::round(NNUE_CP_SCALE * sym_logit) );
        return std::max(-3000, std::min(3000, cp));
    }
}

struct RecordedPos {
    int16_t feats[NNUE_MAX_PIECES];
    int16_t heval;
    int16_t att_us;
    int16_t att_them;
    uint8_t castling;
    Color stm;
};

struct SelfPlayGameData {
    std::vector<RecordedPos> positions;
    std::vector<float> outcomes;
    float weight = 1.0f;
    GameResult result = RES_DRAW;
    int plies = 0;
    int open_attempts = 1;
    int open_path = 0; // 0=legacy, 1=sampled, 2=short_fallback, 3=startpos_fallback
    std::string first_move;
    std::vector<std::string> open_rejects;
    std::string ply_fens[6]; // plies {8, 16, 20, 24, 30, 40}
};

struct SelfPlayConfig {
    std::string player = "aggressive";
    int games = 2000;
    uint64_t nodes_per_move = 4000;
    double time_per_move = 0.0; // if > 0 and nodes_per_move == 0, uses movetime
    int workers = 14;
    int max_per_game = 24;
    uint64_t seed = 1;
    double nnue_aggression = 0.35;
    uint64_t label_nodes = 4000;   // >0: label quiet positions with a neutral search of this many nodes
    std::string teacher = "solid"; // "solid" (hand eval) | "player" (the playing net) | path to a .npz net
    const NNUEWeights* teacher_net = nullptr;  // resolved in run_selfplay
    double node_jitter = 0.25;     // per-move node budget drawn from nodes * [1 - j, 1 + j] to break determinism
    int extra_plies_min = 3, extra_plies_max = 6;  // near-best random plies after the book line
    int open_sample_plies = 0;     // >0: AlphaZero-style sampled openings from startpos (0 = legacy 128-book)
    uint64_t open_nodes = 256;     // node budget per root move during opening sampling
    int open_margin = 150;         // drop moves more than open_margin cp below best
    double open_temp = 30.0;       // softmax temperature in cp
    std::string ply_log_path;      // optional TSV side file logging FENs at plies 8,16,20,24,30,40 & opening telemetry
    std::string out_path = "selfplay.npz";
};

inline void record_ply_snapshot(const Board& b, std::string ply_fens[6]) {
    int pl = b.ply_from_start();
    if (pl == 8)       ply_fens[0] = b.to_fen();
    else if (pl == 16) ply_fens[1] = b.to_fen();
    else if (pl == 20) ply_fens[2] = b.to_fen();
    else if (pl == 24) ply_fens[3] = b.to_fen();
    else if (pl == 30) ply_fens[4] = b.to_fen();
    else if (pl == 40) ply_fens[5] = b.to_fen();
}

inline Move sample_softmax_move(const std::vector<std::pair<Move, int>>& scored,
                                int margin, double temp, std::mt19937_64& rng) {
    int best_sc = -INF_SCORE;
    for (const auto& kv : scored) {
        if (kv.second > best_sc) best_sc = kv.second;
    }
    Move mv = scored[0].first;
    if (temp <= 0.0 || scored.size() == 1) {
        for (const auto& kv : scored) {
            if (kv.second == best_sc) return kv.first;
        }
        return mv;
    }
    double weights[256];
    double sum_w = 0.0;
    size_t n = std::min<size_t>(scored.size(), 256);
    for (size_t i = 0; i < n; ++i) {
        double diff = double(scored[i].second - best_sc);
        double w = (diff >= -double(margin)) ? std::exp(diff / temp) : 0.0;
        weights[i] = w;
        sum_w += w;
    }
    if (sum_w <= 0.0) return mv;
    double r = std::uniform_real_distribution<double>(0.0, sum_w)(rng);
    double acc = 0.0;
    mv = scored[n - 1].first;
    for (size_t i = 0; i < n; ++i) {
        acc += weights[i];
        if (r <= acc) { mv = scored[i].first; break; }
    }
    return mv;
}

inline const char* open_path_name(int p) {
    switch (p) {
        case 0: return "legacy";
        case 1: return "sampled";
        case 2: return "short_fallback";
        default: return "startpos_fallback";
    }
}

inline void init_engine_from_spec(Engine& eng, const std::string& spec,
                                  const NNUEWeights* loaded_net, double nnue_agg_override = -1.0) {
    if (spec == "solid") {
        eng.pers = make_solid_personality();
        eng.set_net(nullptr);
    } else if (spec == "aggressive") {
        eng.pers = make_aggressive_personality();
        eng.set_net(nullptr);
    } else if (spec.rfind("pure:", 0) == 0) {
        eng.pers = make_solid_personality();
        eng.pers.nnue_aggression = 0.0;
        eng.set_net(loaded_net);
    } else {
        eng.pers = make_aggressive_personality();
        if (nnue_agg_override >= 0.0) eng.pers.nnue_aggression = nnue_agg_override;
        eng.set_net(loaded_net);
    }
}

// Smart opening diversification:
// Picks one of the 128 balanced book openings, then plays 2..4 plies choosing ONLY among
// moves within 50 cp of the best move according to symmetric tactical evaluation!
inline void setup_diversified_opening(Board& b, std::mt19937_64& rng, int plies_min = 2, int plies_max = 4,
                                      std::string* out_first_move = nullptr, std::string* out_ply_fens = nullptr) {
    const auto& book = get_book_openings();
    for (int attempt = 0; attempt < 8; ++attempt) {
        b.set_startpos();
        if (out_first_move) out_first_move->clear();
        if (out_ply_fens) { for (int k = 0; k < 6; ++k) out_ply_fens[k].clear(); }
        const auto& line = book[rng() % book.size()];
        bool ok = true;
        for (const char* san : line) {
            Move m = b.parse_san(san);
            if (m == MOVE_NONE) { ok = false; break; }
            b.make_move(m);
            if (out_first_move && b.ply_from_start() == 1) *out_first_move = Board::move_to_uci(m);
            if (out_ply_fens) record_ply_snapshot(b, out_ply_fens);
        }
        if (!ok) continue;

        int extra_plies = plies_min + static_cast<int>(rng() % static_cast<uint64_t>(std::max(1, plies_max - plies_min + 1)));
        for (int p = 0; p < extra_plies; ++p) {
            MoveList legals;
            b.generate_legal(legals);
            if (legals.count == 0) break;

            int move_scores[256];
            int best_sc = -INF_SCORE;
            for (int i = 0; i < legals.count; ++i) {
                b.make_move(legals.moves[i]);
                int sc = -symmetric_qsearch(b, -INF_SCORE, INF_SCORE, 0, 0);
                b.unmake_move(legals.moves[i]);
                move_scores[i] = sc;
                if (sc > best_sc) best_sc = sc;
            }

            std::vector<Move> good;
            good.reserve(legals.count);
            for (int i = 0; i < legals.count; ++i) {
                if (move_scores[i] >= best_sc - 50) {
                    good.push_back(legals.moves[i]);
                }
            }
            Move chosen = good[rng() % good.size()];
            b.make_move(chosen);
            if (out_ply_fens) record_ply_snapshot(b, out_ply_fens);
        }

        // Verify opening remained dynamically balanced (within +-180 cp symmetric)
        if (check_terminal(b) == RES_ONGOING) {
            int bal = symmetric_qsearch(b, -INF_SCORE, INF_SCORE, 0, 0);
            if (std::abs(bal) <= 180) return;
        }
    }
    b.set_startpos();
    if (out_first_move) out_first_move->clear();
    if (out_ply_fens) { for (int k = 0; k < 6; ++k) out_ply_fens[k].clear(); }
}

inline SelfPlayGameData play_one_selfplay_game(Engine& eng_w, Engine& eng_b,
                                               Engine& sampler,
                                               NNUEEvaluator& teacher_nnue,
                                               const NNUEWeights* net,
                                               const SearchLimits& limits,
                                               int max_per_game,
                                               uint64_t game_seed,
                                               const SelfPlayConfig& cfg) {
    std::mt19937_64 rng(game_seed);
    eng_w.new_game();
    eng_b.new_game();

    Board b;
    Board replay_b;

    struct QuietCand {
        int move_idx;
        int16_t att_us;
        int16_t att_them;
        uint8_t castling;
        Color stm;
    };
    std::vector<Move> played_moves;
    played_moves.reserve(260);
    std::vector<QuietCand> cands;
    cands.reserve(80);

    const bool want_ply_log = !cfg.ply_log_path.empty();
    int open_attempts = 1;
    int open_path = 0; // 0=legacy, 1=sampled, 2=short_fallback, 3=startpos_fallback
    std::string first_move;
    std::vector<std::string> open_rejects;
    std::string ply_fens[6];

    if (cfg.open_sample_plies <= 0) {
        setup_diversified_opening(b, rng, cfg.extra_plies_min, cfg.extra_plies_max,
                                  want_ply_log ? &first_move : nullptr,
                                  want_ply_log ? ply_fens : nullptr);
        replay_b = b;
    } else {
        // AlphaZero-style sampled opening from the initial position using a neutral pure:-style
        // sampler on the playing net (eliminates asymmetric overlay bias in root move scoring).
        std::vector<std::pair<Move, int>> scored;
        scored.reserve(64);
        std::vector<Move> attempt_moves;
        attempt_moves.reserve(static_cast<size_t>(cfg.open_sample_plies) + 4);
        std::vector<QuietCand> attempt_cands;
        attempt_cands.reserve(static_cast<size_t>(cfg.open_sample_plies));
        std::string attempt_fens[6];

        auto run_sampled_prefix = [&](int prefix_plies, int bal_limit, std::mt19937_64& s_rng,
                                      std::string& out_fm, char& out_rej_reason) -> bool {
            b.set_startpos();
            attempt_moves.clear();
            attempt_cands.clear();
            out_fm.clear();
            out_rej_reason = 0;
            if (want_ply_log) { for (int k = 0; k < 6; ++k) attempt_fens[k].clear(); }

            bool alive = true;
            for (int p = 0; p < prefix_plies; ++p) {
                if (check_terminal(b) != RES_ONGOING) {
                    alive = false;
                    break;
                }
                Color mover = b.stm;
                sampler.score_root_moves(b, cfg.open_nodes, cfg.open_margin, scored);
                if (scored.empty()) {
                    alive = false;
                    break;
                }
                Move mv = sample_softmax_move(scored, cfg.open_margin, cfg.open_temp, s_rng);
                if (p == 0) out_fm = Board::move_to_uci(mv);

                // Keep quiet positions from ply >= 8 inside the sampled opening in the training candidate pool.
                bool is_quiet_pos = (b.ply_from_start() >= 8) && !b.in_check() &&
                                    !move_is_capture(mv) && !move_is_promo(mv);
                if (is_quiet_pos) {
                    double att_stm = 0.0, att_opp = 0.0;
                    evaluate_symmetric(b, &att_stm, &att_opp);
                    QuietCand qc;
                    qc.move_idx = static_cast<int>(attempt_moves.size());
                    qc.att_us   = static_cast<int16_t>(std::min(3000.0, std::round(att_stm)));
                    qc.att_them = static_cast<int16_t>(std::min(3000.0, std::round(att_opp)));
                    qc.castling = b.castling;
                    qc.stm      = mover;
                    attempt_cands.push_back(qc);
                }

                attempt_moves.push_back(mv);
                b.make_move(mv);
                if (want_ply_log) record_ply_snapshot(b, attempt_fens);
            }

            if (!alive || check_terminal(b) != RES_ONGOING) {
                out_rej_reason = 'T';
                return false;
            }
            sampler.tt.clear();
            sampler.clear_history();
            sampler.color = NO_COLOR;
            SearchLimits bal_lim;
            bal_lim.soft_nodes = std::max<uint64_t>(512, cfg.open_nodes * 2);
            bal_lim.max_nodes  = std::max<uint64_t>(1536, cfg.open_nodes * 6);
            sampler.think(b, bal_lim);
            int bal_stm = sampler.completed_score;
            if (std::abs(bal_stm) <= bal_limit) {
                return true;
            }
            int bal_white = (b.stm == WHITE) ? bal_stm : -bal_stm;
            out_rej_reason = (bal_white > 0) ? 'W' : 'B';
            return false;
        };

        bool opening_ok = false;
        open_attempts = 0;
        for (int attempt = 0; attempt < 8; ++attempt) {
            ++open_attempts;
            std::string fm;
            char rej_reason = 0;
            if (run_sampled_prefix(cfg.open_sample_plies, 150, rng, fm, rej_reason)) {
                replay_b.set_startpos();
                played_moves = std::move(attempt_moves);
                cands = std::move(attempt_cands);
                first_move = fm;
                if (want_ply_log) { for (int k = 0; k < 6; ++k) ply_fens[k] = attempt_fens[k]; }
                open_path = 1; // sampled
                opening_ok = true;
                break;
            } else {
                open_rejects.push_back((fm.empty() ? std::string("-") : fm) + ":" + std::string(1, rej_reason));
            }
        }

        // Book-free fallback after 8 rejected attempts: try a shorter independently seeded sampled prefix
        // (<= 4 plies), and if even that fails start cleanly from the initial position (never human book).
        if (!opening_ok) {
            std::mt19937_64 fb_rng(game_seed ^ 0x9E3779B97F4A7C15ULL);
            int short_plies = std::min(4, cfg.open_sample_plies);
            bool fb_ok = false;
            for (int fb = 0; fb < 2; ++fb) {
                std::string fm;
                char rej_reason = 0;
                if (run_sampled_prefix(short_plies, 200, fb_rng, fm, rej_reason)) {
                    replay_b.set_startpos();
                    played_moves = std::move(attempt_moves);
                    cands = std::move(attempt_cands);
                    first_move = fm;
                    if (want_ply_log) { for (int k = 0; k < 6; ++k) ply_fens[k] = attempt_fens[k]; }
                    open_path = 2; // short_fallback
                    fb_ok = true;
                    break;
                }
            }
            if (!fb_ok) {
                b.set_startpos();
                replay_b.set_startpos();
                played_moves.clear();
                cands.clear();
                first_move.clear();
                if (want_ply_log) { for (int k = 0; k < 6; ++k) ply_fens[k].clear(); }
                open_path = 3; // startpos_fallback
            }
        }
    }

    // Consistent White-perspective adjudication counters
    int white_win_streak = 0;
    int black_win_streak = 0;
    int draw_streak = 0;

    GameResult res = RES_ONGOING;
    while (true) {
        res = check_terminal(b);
        if (res != RES_ONGOING) break;
        if (b.ply_from_start() >= 260) {
            res = RES_DRAW;
            break;
        }

        Color mover = b.stm;
        Engine& active = (mover == WHITE) ? eng_w : eng_b;
        SearchLimits move_limits = limits;
        if (move_limits.max_nodes > 0 && cfg.node_jitter > 0.0) {
            double u = std::uniform_real_distribution<double>(-cfg.node_jitter, cfg.node_jitter)(rng);
            move_limits.max_nodes = std::max<uint64_t>(100, static_cast<uint64_t>(limits.max_nodes * (1.0 + u)));
        }
        Move mv = active.think(b, move_limits);
        if (mv == MOVE_NONE) {
            res = RES_DRAW;
            break;
        }
        int search_score = active.last_score;

        // Symmetric evaluation + attack terms for safe adjudication & auxiliary attack labels
        double att_stm = 0.0, att_opp = 0.0;
        int sym_static_stm = evaluate_symmetric(b, &att_stm, &att_opp);

        bool is_quiet_pos = (b.ply_from_start() >= 8) && !b.in_check() &&
                            !move_is_capture(mv) && !move_is_promo(mv);
        if (is_quiet_pos) {
            QuietCand qc;
            qc.move_idx = static_cast<int>(played_moves.size());
            qc.att_us   = static_cast<int16_t>(std::min(3000.0, std::round(att_stm)));
            qc.att_them = static_cast<int16_t>(std::min(3000.0, std::round(att_opp)));
            qc.castling = b.castling;
            qc.stm      = mover;
            cands.push_back(qc);
        }

        // Adjudication from White's view (requires real material OR forced mate, consistent sign for 6 plies)
        int sym_white = (mover == WHITE) ? sym_static_stm : -sym_static_stm;
        int mat_white = material_balance(b, WHITE);
        bool white_mate = (mover == WHITE && search_score > MATE_BOUND) ||
                          (mover == BLACK && search_score < -MATE_BOUND);
        bool black_mate = (mover == BLACK && search_score > MATE_BOUND) ||
                          (mover == WHITE && search_score < -MATE_BOUND);

        if (white_mate || (sym_white >= 2200 && mat_white >= 400)) {
            ++white_win_streak;
            black_win_streak = 0;
        } else if (black_mate || (sym_white <= -2200 && mat_white <= -400)) {
            ++black_win_streak;
            white_win_streak = 0;
        } else {
            white_win_streak = 0;
            black_win_streak = 0;
        }

        if (b.ply_from_start() >= 120 && b.halfmove_clock >= 20 &&
            std::abs(sym_white) <= 20 && std::abs(mat_white) <= 100) {
            ++draw_streak;
        } else {
            draw_streak = 0;
        }

        played_moves.push_back(mv);
        b.make_move(mv);
        if (want_ply_log) {
            if (b.ply_from_start() == 1 && first_move.empty()) first_move = Board::move_to_uci(mv);
            record_ply_snapshot(b, ply_fens);
        }

        if (white_win_streak >= 6) { res = RES_WHITE_WIN; break; }
        if (black_win_streak >= 6) { res = RES_BLACK_WIN; break; }
        if (draw_streak >= 12)     { res = RES_DRAW; break; }
    }

    // Subsample candidates FIRST (keep a small buffer of +6 so teacher-tactical/mate filtering still yields ~max_per_game),
    // then run expensive teacher labeling ONLY on kept positions!
    int target_keep = (max_per_game > 0) ? max_per_game : static_cast<int>(cands.size());
    int cand_cap = (max_per_game > 0) ? (max_per_game + 6) : static_cast<int>(cands.size());
    if (static_cast<int>(cands.size()) > cand_cap) {
        std::vector<int> indices(cands.size());
        for (size_t i = 0; i < indices.size(); ++i) indices[i] = static_cast<int>(i);
        std::shuffle(indices.begin(), indices.end(), rng);
        std::sort(indices.begin(), indices.begin() + cand_cap);
        std::vector<QuietCand> capped;
        capped.reserve(cand_cap);
        for (int i = 0; i < cand_cap; ++i) capped.push_back(cands[indices[i]]);
        cands = std::move(capped);
    }

    std::vector<RecordedPos> raw_pos;
    raw_pos.reserve(target_keep);
    int cur_idx = 0;
    for (const auto& qc : cands) {
        if (static_cast<int>(raw_pos.size()) >= target_keep) break;
        while (cur_idx < qc.move_idx) {
            replay_b.make_move(played_moves[cur_idx++]);
        }
        int sym_teacher_stm = 0;
        if (cfg.label_nodes > 0) {
            TeacherLabel tl = neutral_search_teacher(replay_b, cfg.label_nodes, cfg.teacher_net);
            // Filter positions that are non-quiet for the neutral teacher (best move is a capture/promo)
            // or already forced mates (avoid +/-3000 clamp skew).
            if (tl.is_mate || (tl.best != MOVE_NONE && (move_is_capture(tl.best) || move_is_promo(tl.best)))) {
                continue;
            }
            sym_teacher_stm = tl.cp;
        } else {
            sym_teacher_stm = compute_symmetric_teacher_cp(replay_b, net, teacher_nnue);
        }
        RecordedPos rp;
        extract_features_padded(replay_b, rp.feats);
        rp.heval    = static_cast<int16_t>(sym_teacher_stm);
        rp.att_us   = qc.att_us;
        rp.att_them = qc.att_them;
        rp.castling = qc.castling;
        rp.stm      = qc.stm;
        raw_pos.push_back(rp);
    }

    SelfPlayGameData out;
    out.result = res;
    out.plies = b.ply_from_start();
    out.open_attempts = open_attempts;
    out.open_path = open_path;
    out.first_move = std::move(first_move);
    out.open_rejects = std::move(open_rejects);
    if (want_ply_log) {
        for (int k = 0; k < 6; ++k) out.ply_fens[k] = std::move(ply_fens[k]);
    }
    out.weight = shaped_weight(res, out.plies);
    out.positions = std::move(raw_pos);
    out.outcomes.resize(out.positions.size());
    for (size_t i = 0; i < out.positions.size(); ++i) {
        if (res == RES_DRAW) out.outcomes[i] = 0.5f;
        else {
            Color winner = (res == RES_WHITE_WIN) ? WHITE : BLACK;
            out.outcomes[i] = (out.positions[i].stm == winner) ? 1.0f : 0.0f;
        }
    }
    return out;
}

inline void run_selfplay(const SelfPlayConfig& cfg_in) {
    auto t0 = std::chrono::steady_clock::now();
    SelfPlayConfig cfg = cfg_in;
    std::unique_ptr<NNUEWeights> net;
    if (cfg.player != "aggressive" && cfg.player != "solid") {
        std::string p = (cfg.player.rfind("pure:", 0) == 0) ? cfg.player.substr(5) : cfg.player;
        net = std::make_unique<NNUEWeights>();
        net->load(p);
    }
    std::unique_ptr<NNUEWeights> teacher_net_owned;
    if (cfg.teacher == "solid") {
        cfg.teacher_net = nullptr;
    } else if (cfg.teacher == "player") {
        if (!net) throw std::runtime_error("--teacher player needs a net player");
        cfg.teacher_net = net.get();
    } else {
        teacher_net_owned = std::make_unique<NNUEWeights>();
        teacher_net_owned->load(cfg.teacher);
        cfg.teacher_net = teacher_net_owned.get();
    }
    const std::string teacher_desc = cfg.teacher_net
        ? "neutral NNUE search with " + (cfg.teacher == "player" ? cfg.player : cfg.teacher)
        : std::string("hand-eval Solid search");
    std::printf("  teacher: %s (%llu nodes per label)\n", teacher_desc.c_str(),
                static_cast<unsigned long long>(cfg.label_nodes));
    if (cfg.open_sample_plies > 0) {
        std::printf("  openings: AlphaZero self-play sampling (plies=%d, open-nodes=%llu, margin=%d cp, temp=%.1f cp)\n",
                    cfg.open_sample_plies, static_cast<unsigned long long>(cfg.open_nodes),
                    cfg.open_margin, cfg.open_temp);
    }

    SearchLimits limits;
    if (cfg.nodes_per_move > 0) {
        limits.max_nodes = cfg.nodes_per_move;
    } else {
        limits.movetime_ms = std::max(1, static_cast<int>(std::round(cfg.time_per_move * 1000.0)));
    }

    std::vector<SelfPlayGameData> results(cfg.games);
    std::atomic<int> next_idx{0};
    std::atomic<int> finished{0};
    std::atomic<size_t> total_pos_running{0};
    std::atomic<int> cnt_w{0}, cnt_b{0}, cnt_d{0};
    std::atomic<uint64_t> sum_plies{0};
    std::mutex print_mtx;

    int n_threads = std::max(1, std::min(cfg.workers, cfg.games));
    std::vector<std::thread> pool;
    pool.reserve(n_threads);

    for (int tid = 0; tid < n_threads; ++tid) {
        pool.emplace_back([&, tid]() {
            Engine eng_w(make_aggressive_personality(), nullptr, 8);
            Engine eng_b(make_aggressive_personality(), nullptr, 8);
            init_engine_from_spec(eng_w, cfg.player, net.get(), cfg.nnue_aggression);
            init_engine_from_spec(eng_b, cfg.player, net.get(), cfg.nnue_aggression);
            Engine sampler(make_solid_personality(), nullptr, 1);
            if (cfg.open_sample_plies > 0) {
                Personality sp = make_solid_personality();
                sp.nnue_aggression = 0.0;
                sampler.pers = sp;
                sampler.set_net(net.get());
                sampler.nnue_tempo = 0;
            }
            NNUEEvaluator teacher_nnue;
            if (net) teacher_nnue.bind(net.get());

            while (true) {
                int g = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (g >= cfg.games) break;
                uint64_t gseed = cfg.seed * 1000003ULL + static_cast<uint64_t>(g) * 6364136223846793005ULL + 1ULL;
                SelfPlayGameData gd = play_one_selfplay_game(
                    eng_w, eng_b, sampler, teacher_nnue, net.get(), limits, cfg.max_per_game, gseed, cfg);

                size_t np = gd.positions.size();
                GameResult r = gd.result;
                int pl = gd.plies;
                results[g] = std::move(gd);

                total_pos_running.fetch_add(np, std::memory_order_relaxed);
                sum_plies.fetch_add(pl, std::memory_order_relaxed);
                if (r == RES_WHITE_WIN) cnt_w.fetch_add(1, std::memory_order_relaxed);
                else if (r == RES_BLACK_WIN) cnt_b.fetch_add(1, std::memory_order_relaxed);
                else cnt_d.fetch_add(1, std::memory_order_relaxed);

                int done = finished.fetch_add(1, std::memory_order_relaxed) + 1;
                if (done % 200 == 0 || done == cfg.games) {
                    std::lock_guard<std::mutex> lk(print_mtx);
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    double avg_pl = double(sum_plies.load()) / std::max(done, 1);
                    std::printf("  [%5.1fs] %d/%d games  %zu positions  W/B/D %d/%d/%d  avg length %.0f plies  (%.1f games/s, %.0f pos/s)\n",
                                el, done, cfg.games, total_pos_running.load(),
                                cnt_w.load(), cnt_b.load(), cnt_d.load(), avg_pl,
                                done / std::max(el, 1e-6), total_pos_running.load() / std::max(el, 1e-6));
                    std::fflush(stdout);
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    // Flatten into contiguous arrays and write compressed .npz
    size_t N = 0;
    for (const auto& gd : results) N += gd.positions.size();

    std::vector<int16_t> feats(N * NNUE_MAX_PIECES);
    std::vector<int16_t> heval(N);
    std::vector<int16_t> attack(N * 2);
    std::vector<uint8_t> castling(N);
    std::vector<float> outcome(N);
    std::vector<float> weight(N);
    std::vector<int32_t> game_id(N);

    double mean_heval = 0.0, mean_out = 0.0;
    size_t off = 0;
    for (int g = 0; g < cfg.games; ++g) {
        const auto& gd = results[g];
        for (size_t i = 0; i < gd.positions.size(); ++i) {
            const auto& rp = gd.positions[i];
            std::memcpy(&feats[off * NNUE_MAX_PIECES], rp.feats, NNUE_MAX_PIECES * sizeof(int16_t));
            heval[off] = rp.heval;
            attack[off * 2 + 0] = rp.att_us;
            attack[off * 2 + 1] = rp.att_them;
            castling[off] = rp.castling;
            outcome[off] = gd.outcomes[i];
            weight[off] = gd.weight;
            game_id[off] = g + 1;
            mean_heval += rp.heval;
            mean_out += gd.outcomes[i];
            ++off;
        }
    }

    npz::NpzWriter writer(true);
    writer.add_raw("feats",    "<i2", {N, NNUE_MAX_PIECES}, feats.data(),    feats.size() * sizeof(int16_t));
    writer.add_raw("heval",    "<i2", {N},                  heval.data(),    heval.size() * sizeof(int16_t));
    writer.add_raw("attack",   "<i2", {N, 2},               attack.data(),   attack.size() * sizeof(int16_t));
    writer.add_raw("castling", "|u1", {N},                  castling.data(), castling.size() * sizeof(uint8_t));
    writer.add_raw("outcome",  "<f4", {N},                  outcome.data(),  outcome.size() * sizeof(float));
    writer.add_raw("weight",   "<f4", {N},                  weight.data(),   weight.size() * sizeof(float));
    writer.add_raw("game",     "<i4", {N},                  game_id.data(),  game_id.size() * sizeof(int32_t));
    writer.save(cfg.out_path);

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (N > 0) { mean_heval /= N; mean_out /= N; }
    if (!cfg.ply_log_path.empty()) {
        std::ofstream pf(cfg.ply_log_path);
        pf << "game\tresult\tplies\topen_path\tattempts\tfirst_move\trejects\tfen8\tfen16\tfen20\tfen24\tfen30\tfen40\n";
        for (int g = 0; g < cfg.games; ++g) {
            const auto& gd = results[g];
            pf << (g + 1) << '\t' << result_str(gd.result) << '\t' << gd.plies << '\t'
               << open_path_name(gd.open_path) << '\t' << gd.open_attempts << '\t'
               << (gd.first_move.empty() ? "-" : gd.first_move) << '\t';
            if (gd.open_rejects.empty()) {
                pf << '-';
            } else {
                for (size_t i = 0; i < gd.open_rejects.size(); ++i) {
                    if (i > 0) pf << ';';
                    pf << gd.open_rejects[i];
                }
            }
            for (int k = 0; k < 6; ++k) {
                pf << '\t' << (gd.ply_fens[k].empty() ? "-" : gd.ply_fens[k]);
            }
            pf << '\n';
        }
        std::printf("  ply-log: wrote %s (%d games)\n", cfg.ply_log_path.c_str(), cfg.games);
    }
    if (cfg.open_sample_plies > 0) {
        uint64_t tot_attempts = 0, games_retried = 0;
        uint64_t n_sampled = 0, n_short_fb = 0, n_startpos_fb = 0;
        uint64_t rej_w = 0, rej_b = 0, rej_t = 0;
        std::unordered_map<std::string, int> rej_by_move;
        for (const auto& gd : results) {
            tot_attempts += gd.open_attempts;
            if (gd.open_attempts > 1 || gd.open_path != 1) ++games_retried;
            if (gd.open_path == 1) ++n_sampled;
            else if (gd.open_path == 2) ++n_short_fb;
            else if (gd.open_path == 3) ++n_startpos_fb;
            for (const auto& r : gd.open_rejects) {
                auto pos = r.find(':');
                std::string mv = (pos == std::string::npos) ? r : r.substr(0, pos);
                char why = (pos != std::string::npos && pos + 1 < r.size()) ? r[pos + 1] : '?';
                if (why == 'W') ++rej_w;
                else if (why == 'B') ++rej_b;
                else ++rej_t;
                rej_by_move[mv]++;
            }
        }
        std::printf("  open-balance: %.3f attempts/game (%llu/%d retried = %.1f%%), paths sampled=%llu short_fb=%llu startpos_fb=%llu\n",
                    double(tot_attempts) / std::max(1, cfg.games),
                    static_cast<unsigned long long>(games_retried), cfg.games,
                    100.0 * double(games_retried) / std::max(1, cfg.games),
                    static_cast<unsigned long long>(n_sampled),
                    static_cast<unsigned long long>(n_short_fb),
                    static_cast<unsigned long long>(n_startpos_fb));
        std::printf("  open-rejects: total=%llu (W-fav=%llu, B-fav=%llu, term=%llu)",
                    static_cast<unsigned long long>(rej_w + rej_b + rej_t),
                    static_cast<unsigned long long>(rej_w),
                    static_cast<unsigned long long>(rej_b),
                    static_cast<unsigned long long>(rej_t));
        std::vector<std::pair<std::string, int>> top_rej(rej_by_move.begin(), rej_by_move.end());
        std::sort(top_rej.begin(), top_rej.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        if (!top_rej.empty()) {
            std::printf("  top1st:");
            for (size_t i = 0; i < std::min<size_t>(top_rej.size(), 6); ++i) {
                std::printf(" %s=%d", top_rej[i].first.c_str(), top_rej[i].second);
            }
        }
        std::printf("\n");
    }
    std::printf("  saved %s (%zu positions in %.2fs, mean heval %+.1f cp, mean outcome %.3f)\n",
                cfg.out_path.c_str(), N, total_s, mean_heval, mean_out);
    std::fflush(stdout);
}

// --------------------------------------------------------------------------
// Native C++ Parallel Match Runner with 128 Openings, Pentanomial Elo +- CI, LOS & SPRT
// --------------------------------------------------------------------------

struct MatchConfig {
    std::string spec_a = "aggressive";
    std::string spec_b = "solid";
    int games = 100;
    double time_per_move = 0.1;
    uint64_t nodes_per_move = 0; // if > 0, overrides time_per_move
    int workers = 12;
    double nnue_agg_a = 0.0;   // same as the UCI default (NNUEAggression 0)
    double nnue_agg_b = 0.0;
    bool use_pawn_corr_a = false;
    bool use_pawn_corr_b = false;
    std::string pgn_path = "games.pgn";
    std::string openings_path;   // optional: one opening per line as SAN moves (default: built-in 128 lines)
    bool use_sprt = false;
    double sprt_elo0 = 0.0;
    double sprt_elo1 = 15.0;
    bool quiet = false;
};

struct MatchGameOutcome {
    int game_idx = 0;
    bool a_is_white = true;
    GameResult result = RES_DRAW;
    int plies = 0;
    int checks_w = 0, checks_b = 0;
    int worst_w = 0, worst_b = 0;
    std::string opening_desc;
    std::string pgn_moves;
    std::string start_fen;   // non-empty when the opening was a FEN line
};

inline std::string format_player_name(const std::string& spec) {
    if (spec == "solid") return "Solid";
    if (spec == "aggressive") return "Aggressive";
    std::string s = spec;
    bool pure = false;
    if (s.rfind("pure:", 0) == 0) { pure = true; s = s.substr(5); }
    size_t slash = s.find_last_of("/\\");
    if (slash != std::string::npos) s = s.substr(slash + 1);
    size_t dot = s.find_last_of('.');
    if (dot != std::string::npos) s = s.substr(0, dot);
    return (pure ? "PureNeuro-" : "Neuro-") + s;
}

inline void compute_elo_stats(double score_a, int n_games, const std::vector<double>& pair_scores,
                              double& out_elo, double& out_ci95, double& out_los) {
    auto prob_to_elo = [](double p) -> double {
        p = std::max(1e-4, std::min(1.0 - 1e-4, p));
        return -400.0 * std::log10(1.0 / p - 1.0);
    };
    double mu = (n_games > 0) ? (score_a / n_games) : 0.5;
    out_elo = prob_to_elo(mu);

    double se_mu = 0.0;
    if (pair_scores.size() >= 2) {
        // Pentanomial standard error on 2-game opening pairs (scores in [0, 1] per game)
        double m = 0.0;
        for (double ps : pair_scores) m += ps;
        m /= pair_scores.size();
        double var = 0.0;
        for (double ps : pair_scores) var += (ps - m) * (ps - m);
        var /= (pair_scores.size() - 1);
        se_mu = std::sqrt(var / pair_scores.size());
    } else if (n_games >= 2) {
        se_mu = std::sqrt(std::max(mu * (1.0 - mu), 0.01) / n_games);
    }

    double p_lo = std::max(1e-4, mu - 1.96 * se_mu);
    double p_hi = std::min(1.0 - 1e-4, mu + 1.96 * se_mu);
    out_ci95 = 0.5 * (prob_to_elo(p_hi) - prob_to_elo(p_lo));

    if (se_mu > 1e-9) {
        double z = (mu - 0.5) / se_mu;
        out_los = 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
    } else {
        out_los = (mu > 0.5) ? 1.0 : (mu < 0.5 ? 0.0 : 0.5);
    }
}

inline int run_match(const MatchConfig& cfg) {
    auto load_if_net = [](const std::string& spec) -> std::unique_ptr<NNUEWeights> {
        if (spec == "aggressive" || spec == "solid") return nullptr;
        std::string p = (spec.rfind("pure:", 0) == 0) ? spec.substr(5) : spec;
        auto w = std::make_unique<NNUEWeights>();
        w->load(p);
        return w;
    };

    auto net_a = load_if_net(cfg.spec_a);
    auto net_b = load_if_net(cfg.spec_b);

    std::string name_a = format_player_name(cfg.spec_a);
    std::string name_b = format_player_name(cfg.spec_b);
    if (name_a == name_b) name_b += "-2";

    SearchLimits limits;
    if (cfg.nodes_per_move > 0) {
        limits.max_nodes = cfg.nodes_per_move;
    } else {
        limits.movetime_ms = std::max(1, static_cast<int>(std::round(cfg.time_per_move * 1000.0)));
    }

    std::vector<std::vector<std::string>> book;
    if (!cfg.openings_path.empty()) {
        std::ifstream f(cfg.openings_path);
        if (!f) throw std::runtime_error("cannot open openings file " + cfg.openings_path);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            // A line containing '/' is a FEN start position; anything else is a list of SAN moves.
            if (line.find('/') != std::string::npos) {
                book.push_back({"__FEN__", line});
                continue;
            }
            std::istringstream ss(line);
            std::vector<std::string> mv;
            std::string tok;
            while (ss >> tok) mv.push_back(tok);
            if (!mv.empty()) book.push_back(std::move(mv));
        }
        if (book.empty()) throw std::runtime_error("no openings in " + cfg.openings_path);
        if (!cfg.quiet) std::printf("openings: %zu lines from %s\n", book.size(), cfg.openings_path.c_str());
    } else {
        for (const auto& line : get_book_openings()) book.emplace_back(line.begin(), line.end());
    }
    int total_games = cfg.games;
    std::vector<MatchGameOutcome> outcomes(total_games);
    std::vector<bool> completed(total_games, false);
    std::atomic<int> next_game{0};
    std::atomic<bool> stop_sprt{false};
    std::string sprt_verdict = "";
    std::mutex mtx;

    std::ofstream pgn_out(cfg.pgn_path);
    double pts_a = 0.0, pts_b = 0.0;
    int checks_a = 0, checks_b = 0;
    int worst_a = 0, worst_b = 0;
    int games_done = 0;

    int n_threads = std::max(1, std::min(cfg.workers, total_games));
    std::vector<std::thread> pool;
    for (int tid = 0; tid < n_threads; ++tid) {
        pool.emplace_back([&]() {
            Engine eng_a(make_aggressive_personality(), nullptr, 16);
            Engine eng_b(make_aggressive_personality(), nullptr, 16);
            init_engine_from_spec(eng_a, cfg.spec_a, net_a.get(), cfg.nnue_agg_a);
            init_engine_from_spec(eng_b, cfg.spec_b, net_b.get(), cfg.nnue_agg_b);
            eng_a.use_pawn_corr = cfg.use_pawn_corr_a;
            eng_b.use_pawn_corr = cfg.use_pawn_corr_b;

            while (!stop_sprt.load(std::memory_order_relaxed)) {
                int g = next_game.fetch_add(1, std::memory_order_relaxed);
                if (g >= total_games) break;

                eng_a.new_game();
                eng_b.new_game();
                bool a_white = (g % 2 == 0);
                const auto& op = book[(g / 2) % book.size()];

                Board b;
                std::ostringstream pgn_ss;
                std::string op_desc;
                std::string start_fen;
                int move_no = 1;
                if (op.size() == 2 && op[0] == "__FEN__") {
                    if (!b.set_fen(op[1])) throw std::runtime_error("bad FEN in openings file: " + op[1]);
                    start_fen = op[1];
                    op_desc = "fen";
                    move_no = b.ply_from_start() / 2 + 1;
                    if (b.stm == BLACK) pgn_ss << move_no << "... ";
                }
                for (size_t i = 0; start_fen.empty() && i < op.size(); ++i) {
                    if (i > 0) op_desc += ' ';
                    op_desc += op[i];
                    Move m = b.parse_san(op[i]);
                    if (m == MOVE_NONE) break;
                    std::string san = b.move_to_san(m);
                    if (b.stm == WHITE) pgn_ss << move_no << ". " << san << ' ';
                    else { pgn_ss << san << ' '; ++move_no; }
                    b.make_move(m);
                }

                int chk_w = 0, chk_b = 0;
                int wst_w = 0, wst_b = 0;
                GameResult res = RES_ONGOING;

                while (b.ply_from_start() < 240) {
                    res = check_terminal(b);
                    if (res != RES_ONGOING) break;
                    Color mover = b.stm;
                    Engine& active = ((mover == WHITE) == a_white) ? eng_a : eng_b;
                    Move mv = active.think(b, limits);
                    if (mv == MOVE_NONE) { res = RES_DRAW; break; }
                    std::string san = b.move_to_san(mv);
                    if (mover == WHITE) pgn_ss << move_no << ". " << san << ' ';
                    else { pgn_ss << san << ' '; ++move_no; }
                    b.make_move(mv);
                    if (b.in_check()) {
                        if (mover == WHITE) ++chk_w; else ++chk_b;
                    }
                    int mw = material_balance(b, mover);
                    if (mover == WHITE) wst_w = std::min(wst_w, mw);
                    else                wst_b = std::min(wst_b, mw);
                }
                if (res == RES_ONGOING) {
                    res = check_terminal(b);
                    if (res == RES_ONGOING) res = RES_DRAW;
                }

                MatchGameOutcome mo;
                mo.game_idx = g;
                mo.a_is_white = a_white;
                mo.result = res;
                mo.plies = b.ply_from_start();
                mo.checks_w = chk_w; mo.checks_b = chk_b;
                mo.worst_w = wst_w;  mo.worst_b = wst_b;
                mo.opening_desc = std::move(op_desc);
                mo.pgn_moves = pgn_ss.str();
                mo.start_fen = std::move(start_fen);

                {
                    std::lock_guard<std::mutex> lk(mtx);
                    outcomes[g] = mo;
                    completed[g] = true;
                    ++games_done;

                    double pa = (res == RES_DRAW) ? 0.5 : (((res == RES_WHITE_WIN) == a_white) ? 1.0 : 0.0);
                    pts_a += pa;
                    pts_b += (1.0 - pa);
                    checks_a += a_white ? chk_w : chk_b;
                    checks_b += a_white ? chk_b : chk_w;
                    worst_a = std::min(worst_a, a_white ? wst_w : wst_b);
                    worst_b = std::min(worst_b, a_white ? wst_b : wst_w);

                    const std::string& w_name = a_white ? name_a : name_b;
                    const std::string& b_name = a_white ? name_b : name_a;

                    if (!cfg.quiet) {
                        std::printf("game %3d: %s (W) vs %s (B)  %s ...  %s  [%d plies]\n",
                                    g + 1, w_name.c_str(), b_name.c_str(),
                                    mo.opening_desc.c_str(), result_str(res), mo.plies);
                        std::fflush(stdout);
                    }

                    if (pgn_out) {
                        pgn_out << "[Event \"" << name_a << " vs " << name_b << "\"]\n"
                                << "[Round \"" << (g + 1) << "\"]\n"
                                << "[White \"" << w_name << "\"]\n"
                                << "[Black \"" << b_name << "\"]\n"
                                << "[Result \"" << result_str(res) << "\"]\n";
                        if (!mo.start_fen.empty())
                            pgn_out << "[SetUp \"1\"]\n[FEN \"" << mo.start_fen << "\"]\n";
                        pgn_out << "\n"
                                << mo.pgn_moves << result_str(res) << "\n\n";
                        pgn_out.flush();
                    }

                    // Optional SPRT check on completed pairs (alpha = 0.05, beta = 0.05 -> bounds +-2.944)
                    if (cfg.use_sprt && games_done >= 20) {
                        std::vector<double> pscores;
                        for (int p = 0; p + 1 < total_games; p += 2) {
                            if (completed[p] && completed[p + 1]) {
                                auto gscore = [&](const MatchGameOutcome& x) {
                                    if (x.result == RES_DRAW) return 0.5;
                                    return ((x.result == RES_WHITE_WIN) == x.a_is_white) ? 1.0 : 0.0;
                                };
                                pscores.push_back(0.5 * (gscore(outcomes[p]) + gscore(outcomes[p + 1])));
                            }
                        }
                        if (pscores.size() >= 10) {
                            double p0 = 1.0 / (1.0 + std::pow(10.0, -cfg.sprt_elo0 / 400.0));
                            double p1 = 1.0 / (1.0 + std::pow(10.0, -cfg.sprt_elo1 / 400.0));
                            double m = 0.0;
                            for (double x : pscores) m += x;
                            m /= pscores.size();
                            double var = 0.0;
                            for (double x : pscores) var += (x - m) * (x - m);
                            var = std::max(var / (pscores.size() - 1), 1e-4);
                            // Gaussian/Pentanomial LLR approximation
                            double llr = double(pscores.size()) * ((m - p0) * (m - p0) < 0 ? 0 : 0);
                            llr = double(pscores.size()) * (2.0 * m * (p1 - p0) - (p1 * p1 - p0 * p0)) / (2.0 * var);
                            if (llr >= 2.944) {
                                sprt_verdict = "SPRT H1 ACCEPTED (elo >= " + std::to_string(int(cfg.sprt_elo1)) + ")";
                                stop_sprt.store(true);
                            } else if (llr <= -2.944) {
                                sprt_verdict = "SPRT H0 ACCEPTED (elo <= " + std::to_string(int(cfg.sprt_elo0)) + ")";
                                stop_sprt.store(true);
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    std::vector<double> pair_scores;
    for (int p = 0; p + 1 < total_games; p += 2) {
        if (completed[p] && completed[p + 1]) {
            auto gscore = [&](const MatchGameOutcome& x) {
                if (x.result == RES_DRAW) return 0.5;
                return ((x.result == RES_WHITE_WIN) == x.a_is_white) ? 1.0 : 0.0;
            };
            pair_scores.push_back(0.5 * (gscore(outcomes[p]) + gscore(outcomes[p + 1])));
        }
    }

    double elo = 0.0, ci95 = 0.0, los = 0.5;
    compute_elo_stats(pts_a, games_done, pair_scores, elo, ci95, los);
    double pct = games_done ? (100.0 * pts_a / games_done) : 0.0;

    std::printf("\nScore: %s %.1f - %.1f %s   (%.1f%%)\n",
                name_a.c_str(), pts_a, pts_b, name_b.c_str(), pct);
    std::printf("Elo difference: %+.1f +/- %.1f (95%% CI, LOS %.1f%%, %zu opening pairs)\n",
                elo, ci95, 100.0 * los, pair_scores.size());
    if (!sprt_verdict.empty()) {
        std::printf("SPRT: %s\n", sprt_verdict.c_str());
    }
    std::printf("  %-20s: %d checks given, deepest material deficit %+.1f\n",
                name_a.c_str(), checks_a, worst_a / 100.0);
    std::printf("  %-20s: %d checks given, deepest material deficit %+.1f\n",
                name_b.c_str(), checks_b, worst_b / 100.0);
    std::printf("Games saved to %s\n", cfg.pgn_path.c_str());
    std::fflush(stdout);
    return 0;
}

} // namespace skyfury
