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

#include "types.h"
#include "attacks.h"
#include "board.h"
#include "eval.h"
#include "nnue.h"
#include "embedded_net.h"
#include "search.h"
#include "selfplay.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include <atomic>
#include <chrono>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef SKYFURY_VERSION
#define SKYFURY_VERSION "2.0"
#endif

using namespace skyfury;

static void pin_to_core(int cpu) {
    if (cpu < 0) return;
    unsigned int ncpu = std::thread::hardware_concurrency();
    if (ncpu > 0 && static_cast<unsigned int>(cpu) >= ncpu) return;
#if defined(_WIN32)
    DWORD_PTR mask = (DWORD_PTR(1) << cpu);
    SetProcessAffinityMask(GetCurrentProcess(), mask);
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
#endif
}

static std::string uci_score_str(int score) {
    if (score > MATE_BOUND) {
        int m = (MATE_SCORE - score + 1) / 2;
        return "mate " + std::to_string(m);
    }
    if (score < -MATE_BOUND) {
        int m = (MATE_SCORE + score + 1) / 2;
        return "mate -" + std::to_string(m);
    }
    return "cp " + std::to_string(score);
}

// --------------------------------------------------------------------------
// Standard perft verification suite
// --------------------------------------------------------------------------
static int cmd_perft() {
    struct PerftCase {
        const char* name;
        const char* fen;
        int depth;
        uint64_t expected;
    };
    static const PerftCase CASES[] = {
        {"Startpos (d5)",
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
         5, 4865609ULL},
        {"Startpos (d6)",
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
         6, 119060324ULL},
        {"Kiwipete (d5)",
         "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
         5, 193690690ULL},
        {"Position 3 - EP & Pins (d6)",
         "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
         6, 11030083ULL},
        {"Position 4 - Promotions/Mirrored (d5)",
         "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
         5, 15833292ULL},
        {"Position 5 - TalkChess (d5)",
         "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
         5, 89941194ULL},
        {"Position 6 - Alternative (d5)",
         "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         5, 164075551ULL}
    };

    bool all_ok = true;
    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const auto& tc : CASES) {
        Board b;
        b.set_fen(tc.fen);
        auto ts = std::chrono::steady_clock::now();
        uint64_t got = b.perft(tc.depth);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        bool ok = (got == tc.expected);
        all_ok &= ok;
        total_nodes += got;
        std::printf("  %-38s  got %12llu  expected %12llu  [%s]  (%6.3fs, %6.1f Mnps)\n",
                    tc.name,
                    static_cast<unsigned long long>(got),
                    static_cast<unsigned long long>(tc.expected),
                    ok ? "PASS" : "FAIL",
                    dt, (got / 1e6) / std::max(dt, 1e-9));
        std::fflush(stdout);
    }

    double tot_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Perft total: %llu nodes in %.3fs = %.1f Mnps  -> %s\n",
                static_cast<unsigned long long>(total_nodes), tot_dt,
                (total_nodes / 1e6) / std::max(tot_dt, 1e-9),
                all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}

// --------------------------------------------------------------------------
// Benchmark mode
// --------------------------------------------------------------------------
static int cmd_bench(int argc, char** argv) {
    int depth = 10;   // "skyfury bench" = the documented reference (depth 10)
    std::string net_path = "";
    int repeat = 1;
    int cpu = -1;     // no CPU pinning unless --cpu N is given
    double nnue_agg = 0.0; // 0.0 = raw network evaluation (the default play setting)
    bool use_pawn_corr = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--depth" && i + 1 < argc) depth = std::atoi(argv[++i]);
        else if (i == 2 && !a.empty() && std::isdigit(static_cast<unsigned char>(a[0]))) depth = std::atoi(a.c_str());
        else if (a == "--net" && i + 1 < argc) net_path = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if (a == "--cpu" && i + 1 < argc) cpu = std::atoi(argv[++i]);
        else if (a == "--nnue-agg" && i + 1 < argc) nnue_agg = std::atof(argv[++i]);
        else if (a == "--use-corr") use_pawn_corr = true;
        else if (a == "--no-corr") use_pawn_corr = false;
    }

    if (cpu >= 0) pin_to_core(cpu);

    static const char* POSITIONS[10] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2PP1N2/PP1NBPPP/R1BQ1RK1 w - - 0 8",
        "r1b2rk1/2q1bppp/p2ppn2/1p6/3NP3/1BN1B3/PPP1QPPP/R4RK1 w - - 0 12",
        "2r3k1/pp3ppp/4p3/8/8/1P3N2/P4PPP/3R2K1 w - - 0 25",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    };

    std::unique_ptr<NNUEWeights> net;
    if (!net_path.empty()) {
        net = std::make_unique<NNUEWeights>();
        net->load(net_path);
    }
#ifdef SKYFURY_HAS_EMBEDDED_NET
    else {
        net = std::make_unique<NNUEWeights>();
        net->load_from_memory(embedded_net_data(), embedded_net_size(), "<embedded>");
    }
#endif

    Personality pers = make_aggressive_personality();
    pers.nnue_aggression = nnue_agg;

    // Allocate one Engine outside timed loop or per-pos (clear TT/history per pos so zero OS malloc noise!)
    Engine eng(pers, net.get(), 16);
    eng.use_pawn_corr = use_pawn_corr;

    double best_dt = 1e9;
    uint64_t final_nodes = 0;

    for (int r = 0; r < repeat; ++r) {
        bool verbose = (r == 0);
        uint64_t total_nodes = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (int p = 0; p < 10; ++p) {
            Board b;
            b.set_fen(POSITIONS[p]);
            eng.new_game(); // Fresh TT, history and Finny cache for each position
            SearchLimits lim;
            lim.max_depth = depth;

            auto ts = std::chrono::steady_clock::now();
            Move mv = eng.think(b, lim);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            total_nodes += eng.nodes;

            if (verbose) {
                std::string san = b.move_to_san(mv);
                std::string fen_short(POSITIONS[p]);
                if (fen_short.size() > 40) fen_short.resize(40);
                std::printf("  %8llu nodes %8.4fs  %8llu nps  best %-7s %s\n",
                            static_cast<unsigned long long>(eng.nodes),
                            dt,
                            static_cast<unsigned long long>(eng.nodes / std::max(dt, 1e-9)),
                            san.c_str(), fen_short.c_str());
            }
        }
        double run_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (run_dt < best_dt) best_dt = run_dt;
        final_nodes = total_nodes;
        std::printf("run %d: %llu nodes in %.4fs = %llu nps\n",
                    r + 1,
                    static_cast<unsigned long long>(total_nodes),
                    run_dt,
                    static_cast<unsigned long long>(total_nodes / std::max(run_dt, 1e-9)));
        std::fflush(stdout);
    }

    std::printf("BEST %llu nodes in %.4fs = %llu nps\n",
                static_cast<unsigned long long>(final_nodes),
                best_dt,
                static_cast<unsigned long long>(final_nodes / std::max(best_dt, 1e-9)));
    return 0;
}

// --------------------------------------------------------------------------
// Batch evaluation and NNUE verification mode
// --------------------------------------------------------------------------
static int cmd_verify_eval(int argc, char** argv) {
    std::string net_path = "";
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--net" && i + 1 < argc) net_path = argv[++i];
    }

    std::unique_ptr<NNUEWeights> net;
    NNUEEvaluator nnue_eval;
    if (!net_path.empty()) {
        net = std::make_unique<NNUEWeights>();
        net->load(net_path);
        nnue_eval.bind(net.get());
    }

    Personality bers = make_aggressive_personality();
    Personality solid = make_solid_personality();

    std::string fen;
    while (std::getline(std::cin, fen)) {
        if (fen.empty()) continue;
        Board b;
        if (!b.set_fen(fen)) continue;
        int ew = evaluate_hand(b, bers, WHITE);
        int eb = evaluate_hand(b, bers, BLACK);
        int es = evaluate_hand(b, solid, WHITE);
        int sym = evaluate_symmetric(b);
        double logit = 0.0;
        double inc_logit = 0.0;
        if (net) {
            nnue_eval.invalidate_finny();
            nnue_eval.reset_root(b);
            logit = nnue_eval.evaluate_logit(b);

            // Also test incremental accumulator across make/unmake if legal move exists!
            MoveList legals;
            b.generate_legal(legals);
            if (legals.count > 0) {
                Move m = legals.moves[0];
                DirtyPiece dp;
                b.make_move(m, &dp);
                nnue_eval.push_move(dp, b.king_sq[WHITE], b.king_sq[BLACK]);
                inc_logit = nnue_eval.evaluate_logit(b);
                nnue_eval.pop();
                b.unmake_move(m);
            } else {
                inc_logit = logit;
            }
        }
        std::printf("%d\t%d\t%d\t%d\t%.8f\t%.8f\n", ew, eb, es, sym, logit, inc_logit);
    }
    return 0;
}

// --------------------------------------------------------------------------
// UCI loop
// --------------------------------------------------------------------------
static int cmd_uci(const std::string& initial_net_path) {
    Personality pers = make_aggressive_personality();
    std::unique_ptr<NNUEWeights> net;
    auto load_default_net = [&]() {
#ifdef SKYFURY_HAS_EMBEDDED_NET
        auto emb = std::make_unique<NNUEWeights>();
        emb->load_from_memory(embedded_net_data(), embedded_net_size(), "<embedded>");
        net = std::move(emb);
#else
        net.reset();
#endif
    };
    if (!initial_net_path.empty()) {
        net = std::make_unique<NNUEWeights>();
        net->load(initial_net_path);
    } else {
        load_default_net();
    }

    Engine engine(pers, net.get(), 64);
    Board board;
    std::thread worker;
    std::atomic<bool> worker_active{false};

    auto stop_worker = [&]() {
        if (worker.joinable()) {
            engine.stop_flag.store(true, std::memory_order_relaxed);
            worker.join();
            worker_active.store(false);
        }
    };

    // The search thread and the input thread both write to stdout: every message is built first and written
    // whole under one lock, so lines (e.g. "readyok" and "info ...") can never interleave.
    std::mutex out_mu;
    auto emit = [&out_mu](const std::string& s) {
        std::lock_guard<std::mutex> lk(out_mu);
        std::cout << s << std::flush;
    };

    auto info_cb = [&emit](int depth, int score, uint64_t nodes, double elapsed, const std::vector<Move>& pv) {
        uint64_t nps = (elapsed > 1e-6) ? static_cast<uint64_t>(nodes / elapsed) : 0;
        int ms = static_cast<int>(elapsed * 1000.0);
        std::ostringstream ss;
        ss << "info depth " << depth
           << " score " << uci_score_str(score)
           << " nodes " << nodes
           << " nps " << nps
           << " time " << ms
           << " pv";
        for (Move m : pv) ss << ' ' << Board::move_to_uci(m);
        ss << "\n";
        emit(ss.str());
    };

    auto lower = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    // Spin options: out-of-range values are clamped to the advertised range.
    auto spin = [](const std::string& v, int lo, int hi) {
        long x = std::strtol(v.c_str(), nullptr, 10);
        return static_cast<int>(std::clamp<long>(x, lo, hi));
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::vector<std::string> tok;
        std::string w;
        while (iss >> w) tok.push_back(w);
        if (tok.empty()) continue;

        const std::string& cmd = tok[0];
        if (cmd == "uci") {
            emit(std::string("id name Skyfury ") + SKYFURY_VERSION + "\n"
                 "id author Artanis\n"
                 "option name Hash type spin default 64 min 1 max 2048\n"
                 "option name EvalFile type string default <empty>\n"
                 "option name Aggression type spin default 100 min 0 max 500\n"
                 "option name Caution type spin default 70 min 0 max 200\n"
                 "option name Contempt type spin default 60 min 0 max 500\n"
                 "option name OwnPawn type spin default 85 min 50 max 150\n"
                 "option name OwnQueen type spin default 960 min 700 max 1200\n"
                 "option name QuietChecks type check default true\n"
                 "option name NNUEAggression type spin default 0 min 0 max 200\n"
                 "option name UsePawnCorrHist type check default false\n"
                 "option name Move Overhead type spin default 10 min 0 max 5000\n"
                 "option name SacrificeSearch type check default false\n"
                 "option name DrawAware type check default false\n"
                 "option name EvalCache type check default true\n"
                 "option name DrawWeight type spin default 100 min 0 max 400\n"
                 "uciok\n");
        } else if (cmd == "isready") {
            emit("readyok\n");
        } else if (cmd == "setoption") {
            stop_worker();
            size_t n_idx = 0, v_idx = 0;
            for (size_t i = 1; i < tok.size(); ++i) {
                if (tok[i] == "name") n_idx = i;
                else if (tok[i] == "value") v_idx = i;
            }
            if (n_idx > 0 && v_idx > n_idx + 1 && v_idx + 1 <= tok.size()) {
                std::string name;
                for (size_t i = n_idx + 1; i < v_idx; ++i) {
                    if (!name.empty()) name += ' ';
                    for (char ch : tok[i]) name += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                std::string val_str;
                for (size_t i = v_idx + 1; i < tok.size(); ++i) {
                    if (!val_str.empty()) val_str += ' ';
                    val_str += tok[i];
                }

                const std::string val_lc = lower(val_str);
                const bool val_true = (val_lc == "true" || val_lc == "1");
                bool known = true;
                if (name == "evalfile") {
                    if (val_lc.empty() || val_lc == "<empty>" || val_lc == "default") {
                        try {
                            load_default_net();
                            engine.set_net(net.get());
                        } catch (const std::exception& ex) {
                            emit(std::string("info string Failed loading embedded EvalFile: ") + ex.what() + "\n");
                        }
                    } else if (val_lc == "none") {
                        net.reset();
                        engine.set_net(nullptr);
                    } else {
                        // A bad file leaves the current network in place.
                        try {
                            auto new_net = std::make_unique<NNUEWeights>();
                            new_net->load(val_str);
                            net = std::move(new_net);
                            engine.set_net(net.get());
                        } catch (const std::exception& ex) {
                            emit(std::string("info string Failed loading EvalFile (keeping the current network): ") +
                                 ex.what() + "\n");
                        }
                    }
                } else if (name == "hash") {
                    try {
                        engine.tt.resize_mb(static_cast<size_t>(spin(val_str, 1, 2048)));
                    } catch (const std::exception&) {
                        emit("info string Not enough memory for that Hash size; keeping the previous table\n");
                    }
                } else if (name == "quietchecks") {
                    engine.pers.quiet_checks = val_true;
                } else if (name == "usepawncorrhist") {
                    engine.use_pawn_corr = val_true;
                } else if (name == "aggression") {
                    engine.pers.aggression = spin(val_str, 0, 500) / 100.0;
                } else if (name == "caution") {
                    engine.pers.caution = spin(val_str, 0, 200) / 100.0;
                } else if (name == "contempt") {
                    engine.pers.contempt = spin(val_str, 0, 500);
                } else if (name == "ownpawn") {
                    engine.pers.own_pawn = spin(val_str, 50, 150);
                } else if (name == "ownqueen") {
                    engine.pers.own_queen = spin(val_str, 700, 1200);
                } else if (name == "sacrificesearch") {
                    engine.sacrifice_search = val_true;
                } else if (name == "drawweight") {
                    engine.draw_weight = spin(val_str, 0, 400);
                } else if (name == "evalcache") {
                    engine.use_eval_cache = val_true;
                } else if (name == "drawaware") {
                    engine.draw_aware = val_true;
                } else if (name == "move overhead") {
                    engine.move_overhead_ms = spin(val_str, 0, 5000);
                } else if (name == "nnueaggression") {
                    engine.pers.nnue_aggression = spin(val_str, 0, 200) / 100.0;
                } else {
                    known = false; // unknown options (e.g. a GUI's "Threads" or "Ponder") are ignored
                }
                if (known) engine.new_game();
            }
        } else if (cmd == "ucinewgame") {
            stop_worker();
            engine.new_game();
            board.set_startpos();
        } else if (cmd == "position") {
            stop_worker();
            size_t moves_idx = tok.size();
            for (size_t i = 1; i < tok.size(); ++i) {
                if (tok[i] == "moves") { moves_idx = i; break; }
            }
            if (tok.size() > 1 && tok[1] == "startpos") {
                board.set_startpos();
            } else if (tok.size() > 2 && tok[1] == "fen") {
                std::string fen;
                for (size_t i = 2; i < moves_idx; ++i) {
                    if (!fen.empty()) fen += ' ';
                    fen += tok[i];
                }
                board.set_fen(fen);
            }
            for (size_t i = moves_idx + 1; i < tok.size(); ++i) {
                Move m = board.parse_uci(tok[i]);
                if (m != MOVE_NONE) board.make_move(m);
                // Keep room for a full search (MAX_PLY plies plus quiescence) above the game history.
                if (board.hist_ply > MAX_GAME_PLY - 4 * MAX_PLY) board.compact_history();
            }
        } else if (cmd == "go") {
            stop_worker();
            if (tok.size() >= 3 && tok[1] == "perft") {
                int d = std::atoi(tok[2].c_str());
                auto ts = std::chrono::steady_clock::now();
                uint64_t n = board.perft(d);
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                std::ostringstream ss;
                ss << "Nodes searched: " << n << " (" << int(n / std::max(dt, 1e-9)) << " nps)\n";
                emit(ss.str());
                continue;
            }
            SearchLimits lim;
            bool hold_bestmove = false; // infinite / ponder: bestmove only after "stop" (or "ponderhit")
            static const char* GO_KEYWORDS[] = {"wtime", "btime", "winc", "binc", "movestogo", "movetime", "depth",
                                                "nodes", "mate", "infinite", "ponder", "searchmoves"};
            auto is_keyword = [&](const std::string& t) {
                for (const char* k : GO_KEYWORDS) if (t == k) return true;
                return false;
            };
            auto num = [&](size_t& i) { return std::atol(tok[++i].c_str()); };
            for (size_t i = 1; i < tok.size(); ++i) {
                const std::string& t = tok[i];
                bool has_val = i + 1 < tok.size();
                // Clocks below zero (a flagged GUI clock) mean "no time left", not "unknown".
                if (t == "wtime" && has_val) lim.wtime_ms = static_cast<int>(std::max(0L, num(i)));
                else if (t == "btime" && has_val) lim.btime_ms = static_cast<int>(std::max(0L, num(i)));
                else if (t == "winc" && has_val) lim.winc_ms = static_cast<int>(std::max(0L, num(i)));
                else if (t == "binc" && has_val) lim.binc_ms = static_cast<int>(std::max(0L, num(i)));
                else if (t == "movestogo" && has_val) lim.movestogo = static_cast<int>(std::max(0L, num(i)));
                else if (t == "movetime" && has_val) lim.movetime_ms = static_cast<int>(std::max(0L, num(i)));
                else if (t == "depth" && has_val) {
                    lim.max_depth = static_cast<int>(std::clamp(num(i), 1L, 1000L));
                    lim.depth_limited = true;
                } else if (t == "nodes" && has_val) {
                    lim.max_nodes = std::max<uint64_t>(1, std::strtoull(tok[++i].c_str(), nullptr, 10));
                    lim.strict_nodes = true;
                } else if (t == "infinite") {
                    lim.infinite = true;
                    hold_bestmove = true;
                } else if (t == "ponder") {
                    // Skyfury does not offer Ponder; if a GUI sends it anyway, search until "ponderhit"/"stop".
                    lim.infinite = true;
                    hold_bestmove = true;
                } else if (t == "searchmoves") {
                    size_t given = 0;
                    while (i + 1 < tok.size() && !is_keyword(tok[i + 1])) {
                        ++given;
                        Move m = board.parse_uci(tok[++i]);
                        if (m != MOVE_NONE) lim.searchmoves.push_back(m);
                    }
                    if (lim.searchmoves.empty())
                        emit(given ? "info string searchmoves: none of the moves is legal; searching all moves\n"
                                   : "info string searchmoves: no moves given; searching all moves\n");
                }
                // "mate N" is not supported; it is skipped and the search runs as without it.
            }
            Board search_copy = board;
            // Clear the stop flag here, before the worker exists: a "stop" read right after "go" must not be
            // lost (it used to be cleared inside think(), after the input thread had already set it -> hang).
            engine.stop_flag.store(false, std::memory_order_relaxed);
            worker_active.store(true);
            worker = std::thread([&, search_copy, lim, hold_bestmove]() mutable {
                Move mv = engine.think(search_copy, lim, info_cb);
                // UCI: in infinite (and ponder) mode, bestmove is sent only after "stop", even if the search ended early.
                if (hold_bestmove)
                    while (!engine.stop_flag.load(std::memory_order_relaxed))
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                emit("bestmove " + Board::move_to_uci(mv) + "\n");
                worker_active.store(false);
            });
        } else if (cmd == "ponderhit") {
            stop_worker(); // no pondering support: answer with the move found so far
        } else if (cmd == "eval") {
            // Debug command; it shares the engine's evaluator, so it is not allowed while a search is running.
            if (worker_active.load()) {
                emit("info string eval is unavailable during a search; send stop first\n");
            } else {
                // A diagnostic evaluation may use the opposite perspective to the last search.
                const Color search_color = engine.color;
                engine.color = board.stm;
                if (engine.net) engine.nnue.reset_root(board);
                const int score = engine.evaluate_uncached(board);
                engine.color = search_color;
                std::ostringstream ss;
                ss << "eval " << score << " cp (symmetric: " << evaluate_symmetric(board) << " cp)\n";
                emit(ss.str());
            }
        } else if (cmd == "d") {
            std::ostringstream ss;
            ss << "FEN: " << board.to_fen() << "\nKey: " << std::hex << board.key << std::dec << "\n";
            emit(ss.str());
        } else if (cmd == "stop") {
            stop_worker();
        } else if (cmd == "quit") {
            stop_worker();
            break;
        }
    }
    stop_worker();
    return 0;
}

// label: score FENs with the neutral self-taught teacher (same settings as neutral_search_teacher_cp)
// at several node budgets, each from a fresh TT. Used to measure how teacher quality grows with nodes.
// Output CSV: idx,<score_N>,<depth_N>,... for each budget N, scores from the side to move, clamped +-3000.
static int cmd_label(int argc, char** argv) {
    std::string net_path, fens_path, out_path = "label_out.csv";
    std::vector<uint64_t> budgets;
    int threads = 8;
    bool hard_nodes = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--net" && i + 1 < argc) net_path = argv[++i];
        else if (a == "--fens" && i + 1 < argc) fens_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--hard-nodes") hard_nodes = true;
        else if (a == "--nodes" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) budgets.push_back(std::strtoull(tok.c_str(), nullptr, 10));
        }
    }
    if (net_path.empty() || fens_path.empty() || budgets.empty()) {
        std::cerr << "Usage: skyfury label --net W.npz --fens F.txt --nodes 8000,32000 [--threads N] [--hard-nodes] [--out F.csv]\n";
        return 1;
    }
    NNUEWeights net;
    net.load(net_path);
    std::vector<std::string> fens;
    {
        std::ifstream in(fens_path);
        std::string line;
        while (std::getline(in, line)) if (!line.empty()) fens.push_back(line);
    }
    const size_t nb = budgets.size();
    std::vector<int> score(fens.size() * nb), depth(fens.size() * nb);
    std::atomic<size_t> next{0}, done{0};
    auto t0 = std::chrono::steady_clock::now();
    auto worker = [&]() {
        Personality p = make_solid_personality();
        p.nnue_aggression = 0.0;
        Engine eng(p, nullptr, 16);
        eng.set_net(&net);
        eng.nnue_tempo = 0;
        for (;;) {
            size_t i = next.fetch_add(1);
            if (i >= fens.size()) break;
            for (size_t k = 0; k < nb; ++k) {
                Board b;
                b.set_fen(fens[i]);
                eng.tt.clear();
                eng.clear_history();
                eng.color = NO_COLOR;
                SearchLimits L;
                if (hard_nodes) {
                    L.max_nodes = budgets[k];
                } else {
                    L.soft_nodes = std::max<uint64_t>(200, (budgets[k] * 55) / 100);
                    L.max_nodes  = std::max<uint64_t>(budgets[k] * 3, budgets[k] + 4096);
                }
                eng.think(b, L);
                score[i * nb + k] = std::max(-3000, std::min(3000, eng.completed_score));
                depth[i * nb + k] = eng.completed_depth;
            }
            size_t d = ++done;
            if (d % 100 == 0) {
                double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "%zu/%zu positions, %.0fs\n", d, fens.size(), s);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    std::ofstream out(out_path);
    out << "idx";
    for (auto n : budgets) out << ",score_" << n << ",depth_" << n;
    out << "\n";
    for (size_t i = 0; i < fens.size(); ++i) {
        out << i;
        for (size_t k = 0; k < nb; ++k) out << "," << score[i * nb + k] << "," << depth[i * nb + k];
        out << "\n";
    }
    std::fprintf(stderr, "wrote %s\n", out_path.c_str());
    return 0;
}

static int run_main(int argc, char** argv) {
    attacks::init();
    zobrist::init();

    std::string mode = "uci";
    std::string uci_net = "";
    if (argc >= 2) {
        std::string arg1 = argv[1];
        if (arg1 == "--net" && argc >= 3) {
            mode = "uci";
            uci_net = argv[2];
        } else {
            mode = arg1;
        }
    }

    if (mode == "uci") {
        for (int i = 2; i < argc - 1; ++i) {
            if (std::string(argv[i]) == "--net") uci_net = argv[i + 1];
        }
        return cmd_uci(uci_net);
    }
    if (mode == "perft") {
        return cmd_perft();
    }
    if (mode == "bench") {
        return cmd_bench(argc, argv);
    }
    if (mode == "verify-eval") {
        return cmd_verify_eval(argc, argv);
    }
    if (mode == "selfplay") {
        SelfPlayConfig cfg;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--player" && i + 1 < argc) cfg.player = argv[++i];
            else if (a == "--games" && i + 1 < argc) cfg.games = std::atoi(argv[++i]);
            else if (a == "--nodes" && i + 1 < argc) cfg.nodes_per_move = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--time" && i + 1 < argc) { cfg.time_per_move = std::atof(argv[++i]); if (cfg.time_per_move > 0) cfg.nodes_per_move = 0; }
            else if (a == "--workers" && i + 1 < argc) cfg.workers = std::atoi(argv[++i]);
            else if (a == "--max-per-game" && i + 1 < argc) cfg.max_per_game = std::atoi(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) cfg.seed = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--nnue-agg" && i + 1 < argc) cfg.nnue_aggression = std::atof(argv[++i]);
            else if (a == "--label-nodes" && i + 1 < argc) cfg.label_nodes = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--teacher" && i + 1 < argc) cfg.teacher = argv[++i];
            else if (a == "--node-jitter" && i + 1 < argc) cfg.node_jitter = std::atof(argv[++i]);
            else if (a == "--plies-min" && i + 1 < argc) cfg.extra_plies_min = std::atoi(argv[++i]);
            else if (a == "--plies-max" && i + 1 < argc) cfg.extra_plies_max = std::atoi(argv[++i]);
            else if (a == "--open-sample-plies" && i + 1 < argc) cfg.open_sample_plies = std::atoi(argv[++i]);
            else if (a == "--open-nodes" && i + 1 < argc) cfg.open_nodes = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--open-margin" && i + 1 < argc) cfg.open_margin = std::atoi(argv[++i]);
            else if (a == "--open-temp" && i + 1 < argc) cfg.open_temp = std::atof(argv[++i]);
            else if (a == "--ply-log" && i + 1 < argc) cfg.ply_log_path = argv[++i];
            else if (a == "--out" && i + 1 < argc) cfg.out_path = argv[++i];
        }
        run_selfplay(cfg);
        return 0;
    }
    if (mode == "match") {
        MatchConfig cfg;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--a" && i + 1 < argc) cfg.spec_a = argv[++i];
            else if (a == "--b" && i + 1 < argc) cfg.spec_b = argv[++i];
            else if (a == "--games" && i + 1 < argc) cfg.games = std::atoi(argv[++i]);
            else if (a == "--time" && i + 1 < argc) cfg.time_per_move = std::atof(argv[++i]);
            else if (a == "--nodes" && i + 1 < argc) cfg.nodes_per_move = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--workers" && i + 1 < argc) cfg.workers = std::atoi(argv[++i]);
            else if (a == "--nnue-agg-a" && i + 1 < argc) cfg.nnue_agg_a = std::atof(argv[++i]);
            else if (a == "--nnue-agg-b" && i + 1 < argc) cfg.nnue_agg_b = std::atof(argv[++i]);
            else if (a == "--use-corr-a") cfg.use_pawn_corr_a = true;
            else if (a == "--use-corr-b") cfg.use_pawn_corr_b = true;
            else if (a == "--no-corr-a") cfg.use_pawn_corr_a = false;
            else if (a == "--no-corr-b") cfg.use_pawn_corr_b = false;
            else if (a == "--openings" && i + 1 < argc) cfg.openings_path = argv[++i];
            else if (a == "--pgn" && i + 1 < argc) cfg.pgn_path = argv[++i];
            else if (a == "--sprt" && i + 2 < argc) {
                cfg.use_sprt = true;
                cfg.sprt_elo0 = std::atof(argv[++i]);
                cfg.sprt_elo1 = std::atof(argv[++i]);
            }
            else if (a == "--quiet") cfg.quiet = true;
        }
        return run_match(cfg);
    }
    if (mode == "label") {
        return cmd_label(argc, argv);
    }

    std::cerr << "Usage: skyfury [uci|perft|bench|selfplay|match|label|verify-eval] [options]\n";
    return 1;
}

#if defined(_WIN32)
// Windows 10/11 "power throttling" (EcoQoS, the Task Manager "efficiency mode") applies to processes whose window is
// minimised or in the background, e.g. an engine started by a bot or a GUI. On hybrid CPUs it moves the threads to
// the efficiency cores at reduced clocks, which roughly halved search speed on a 13th-gen Intel laptop. Opt out once
// at start-up. SetProcessInformation is looked up at run time, so the binary still starts where it does not exist.
static void disable_power_throttling() {
    struct PowerThrottlingState { ULONG Version, ControlMask, StateMask; };   // PROCESS_POWER_THROTTLING_STATE
    using SetProcessInformationFn = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (k32 == nullptr) return;
    auto fn = reinterpret_cast<SetProcessInformationFn>(
        reinterpret_cast<void (*)()>(GetProcAddress(k32, "SetProcessInformation")));
    if (fn == nullptr) return;
    // Version 1; control EXECUTION_SPEED (0x1) with its state bit clear = "never throttle execution speed".
    PowerThrottlingState st{1, 0x1, 0};
    fn(GetCurrentProcess(), 4 /* ProcessPowerThrottling */, &st, sizeof(st));
}
#endif

int main(int argc, char** argv) {
#if defined(_WIN32)
    disable_power_throttling();
#endif
    // Report errors (bad files, out of memory, ...) as a message and exit code instead of an abort.
    try {
        return run_main(argc, argv);
    } catch (const std::exception& ex) {
        std::cerr << "skyfury: error: " << ex.what() << "\n";
        return 1;
    }
}
