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

#include <vector>
#include <string>

namespace skyfury {

// 128 diverse, balanced standard openings (4 to 10 plies each) in SAN/UCI-friendly form.
// Verified legal and balanced across Open, Semi-Open, Closed, Indian, and Flank systems.
inline const std::vector<std::vector<const char*>>& get_book_openings() {
    static const std::vector<std::vector<const char*>> BOOK = {
        // --- Open Games (1.e4 e5) ---
        {"e4", "e5", "Nf3", "Nc6", "Bb5", "a6"},                 // Ruy Lopez Morphy
        {"e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6"},                // Ruy Lopez Berlin
        {"e4", "e5", "Nf3", "Nc6", "Bb5", "Bc5"},                // Ruy Lopez Classical
        {"e4", "e5", "Nf3", "Nc6", "Bb5", "d6"},                 // Ruy Lopez Steinitz
        {"e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"},                // Giuoco Piano
        {"e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"},                // Two Knights Defense
        {"e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6"},   // Giuoco Pianissimo / c3
        {"e4", "e5", "Nf3", "Nc6", "Bc4", "Be7"},                // Hungarian Defense
        {"e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Nf6"}, // Scotch Nf6
        {"e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Bc5"}, // Scotch Bc5
        {"e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Bc4", "Bc5"},  // Scotch Gambit
        {"e4", "e5", "Nf3", "Nc6", "Nc3", "Nf6"},                // Four Knights
        {"e4", "e5", "Nf3", "Nc6", "Nc3", "Nf6", "Bb5", "Bb4"},  // Four Knights Spanish
        {"e4", "e5", "Nf3", "Nf6", "Nxe5", "d6", "Nf3", "Nxe4"}, // Petrov Classical
        {"e4", "e5", "Nf3", "Nf6", "d4", "Nxe4"},                // Petrov Steinitz
        {"e4", "e5", "Nf3", "d6", "d4", "Nf6"},                  // Philidor Hanham
        {"e4", "e5", "Nc3", "Nf6", "f4", "d5"},                  // Vienna Falkbeer
        {"e4", "e5", "Nc3", "Nc6", "Bc4", "Bc5"},                // Vienna Bc4
        {"e4", "e5", "Bc4", "Nf6", "d3", "c6"},                  // Bishop's Opening
        {"e4", "e5", "d4", "exd4", "c3", "d5"},                  // Danish/Center Counter
        {"e4", "e5", "f4", "Bc5", "Nf3", "d6"},                  // King's Gambit Declined
        {"e4", "e5", "f4", "d5", "exd5", "e4"},                  // Falkbeer Countergambit

        // --- Sicilian Defense (1.e4 c5) ---
        {"e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6"},  // Open Sicilian d6
        {"e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "Nf6"}, // Open Sicilian Nc6
        {"e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4", "a6"},   // Sicilian Kan
        {"e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4", "Nc6"},  // Sicilian Taimanov
        {"e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "g6"},  // Accelerated Dragon
        {"e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "e5"},  // Sicilian Kalashnikov/Sveshnikov
        {"e4", "c5", "Nf3", "d6", "Bb5+", "Bd7"},                // Sicilian Moscow
        {"e4", "c5", "Nf3", "Nc6", "Bb5", "g6"},                 // Sicilian Rossolimo g6
        {"e4", "c5", "Nf3", "Nc6", "Bb5", "e6"},                 // Sicilian Rossolimo e6
        {"e4", "c5", "c3", "Nf6", "e5", "Nd5"},                  // Sicilian Alapin Nf6
        {"e4", "c5", "c3", "d5", "exd5", "Qxd5"},                // Sicilian Alapin d5
        {"e4", "c5", "Nc3", "Nc6", "g3", "g6"},                  // Closed Sicilian
        {"e4", "c5", "Nc3", "Nc6", "f4", "g6"},                  // Grand Prix Attack
        {"e4", "c5", "Nc3", "d6", "Nf3", "Nf6"},                 // Sicilian 2.Nc3
        {"e4", "c5", "d4", "cxd4", "c3", "Nf6"},                 // Morra Declined Nf6

        // --- French Defense (1.e4 e6) ---
        {"e4", "e6", "d4", "d5", "Nc3", "Nf6"},                  // French Classical
        {"e4", "e6", "d4", "d5", "Nc3", "Bb4"},                  // French Winawer
        {"e4", "e6", "d4", "d5", "Nd2", "Nf6"},                  // French Tarrasch Nf6
        {"e4", "e6", "d4", "d5", "Nd2", "c5"},                   // French Tarrasch c5
        {"e4", "e6", "d4", "d5", "e5", "c5"},                    // French Advance
        {"e4", "e6", "d4", "d5", "exd5", "exd5", "Nf3", "Nf6"},  // French Exchange
        {"e4", "e6", "d3", "d5", "Nd2", "Nf6"},                  // King's Indian Attack

        // --- Caro-Kann Defense (1.e4 c6) ---
        {"e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Bf5"},  // Caro-Kann Classical
        {"e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nd7"},  // Caro-Kann Karpov
        {"e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6"},  // Caro-Kann Tartakower
        {"e4", "c6", "d4", "d5", "e5", "Bf5"},                   // Caro-Kann Advance Bf5
        {"e4", "c6", "d4", "d5", "e5", "c5"},                    // Caro-Kann Advance c5
        {"e4", "c6", "d4", "d5", "exd5", "cxd5", "c4", "Nf6"},   // Caro-Kann Panov-Botvinnik
        {"e4", "c6", "d4", "d5", "exd5", "cxd5", "Bd3", "Nc6"},  // Caro-Kann Exchange
        {"e4", "c6", "Nc3", "d5", "Nf3", "Bg4"},                 // Caro-Kann Two Knights

        // --- Pirc, Modern, Alekhine, Scandinavian ---
        {"e4", "d6", "d4", "Nf6", "Nc3", "g6"},                  // Pirc Defense
        {"e4", "d6", "d4", "Nf6", "Nc3", "e5"},                  // Philidor via Pirc
        {"e4", "g6", "d4", "Bg7", "Nc3", "d6"},                  // Modern Defense
        {"e4", "Nf6", "e5", "Nd5", "d4", "d6"},                  // Alekhine Main
        {"e4", "Nf6", "e5", "Nd5", "c4", "Nb6"},                 // Alekhine Four Pawns/Exchange
        {"e4", "d5", "exd5", "Qxd5", "Nc3", "Qa5"},              // Scandinavian Qa5
        {"e4", "d5", "exd5", "Qxd5", "Nc3", "Qd6"},              // Scandinavian Qd6
        {"e4", "d5", "exd5", "Nf6", "d4", "Nxd5"},               // Scandinavian Nf6
        {"e4", "Nc6", "Nf3", "e5"},                              // Nimzowitsch / Open
        {"e4", "Nc6", "d4", "d5"},                               // Nimzowitsch d5

        // --- Queen's Gambit (1.d4 d5 2.c4) ---
        {"d4", "d5", "c4", "e6", "Nc3", "Nf6"},                  // QGD Main
        {"d4", "d5", "c4", "e6", "Nc3", "Be7"},                  // QGD Alatortsev
        {"d4", "d5", "c4", "e6", "Nf3", "Nf6", "Bg5", "Be7"},    // QGD Orthodox
        {"d4", "d5", "c4", "e6", "Nf3", "Nf6", "g3", "Be7"},     // Catalan Closed
        {"d4", "d5", "c4", "e6", "Nf3", "Nf6", "g3", "dxc4"},    // Catalan Open
        {"d4", "d5", "c4", "e6", "Nc3", "c5"},                   // Tarrasch Defense
        {"d4", "d5", "c4", "e6", "Nf3", "c6"},                   // Semi-Slav
        {"d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "dxc4"},   // Slav Main
        {"d4", "d5", "c4", "c6", "Nf3", "Nf6", "e3", "Bf5"},     // Slav Slow
        {"d4", "d5", "c4", "c6", "cxd5", "cxd5", "Nc3", "Nf6"},  // Slav Exchange
        {"d4", "d5", "c4", "dxc4", "Nf3", "Nf6", "e3", "e6"},    // QGA Main
        {"d4", "d5", "c4", "dxc4", "e4", "e5"},                  // QGA Central e4
        {"d4", "d5", "c4", "Nc6", "Nf3", "Bg4"},                 // Chigorin Defense

        // --- Queen's Pawn Specials (London, Torre, Trompowsky, Colle) ---
        {"d4", "d5", "Bf4", "Nf6", "e3", "e6"},                  // London System e6
        {"d4", "d5", "Bf4", "Nf6", "e3", "c5"},                  // London System c5
        {"d4", "Nf6", "Bf4", "g6", "e3", "Bg7"},                 // London vs KID
        {"d4", "Nf6", "Bg5", "e6", "e4", "h6"},                  // Trompowsky e6
        {"d4", "Nf6", "Bg5", "Ne4", "Bf4", "d5"},                // Trompowsky Ne4
        {"d4", "d5", "Nf3", "Nf6", "Bg5", "e6"},                 // Torre Attack
        {"d4", "d5", "Nf3", "Nf6", "e3", "c5"},                  // Colle System

        // --- Indian Defenses (1.d4 Nf6 2.c4) ---
        {"d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "e3", "O-O"},    // Nimzo-Indian Rubinstein
        {"d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "Qc2", "O-O"},   // Nimzo-Indian Classical
        {"d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "Nf3", "b6"},    // Nimzo-Indian Kasparov
        {"d4", "Nf6", "c4", "e6", "Nf3", "b6", "g3", "Bb7"},     // Queen's Indian Main
        {"d4", "Nf6", "c4", "e6", "Nf3", "b6", "a3", "Bb7"},     // Queen's Indian Petrosian
        {"d4", "Nf6", "c4", "e6", "Nf3", "Bb4+", "Bd2", "Qe7"},  // Bogo-Indian
        {"d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6"},     // King's Indian Classical
        {"d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "Nf3", "O-O"},   // King's Indian Fianchetto/Quiet
        {"d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "f3", "O-O"}, // KID Saemisch
        {"d4", "Nf6", "c4", "g6", "Nc3", "d5", "cxd5", "Nxd5"},  // Grunfeld Exchange
        {"d4", "Nf6", "c4", "g6", "Nc3", "d5", "Nf3", "Bg7"},    // Grunfeld Russian/3.Nf3
        {"d4", "Nf6", "c4", "g6", "Nf3", "Bg7", "g3", "O-O"},    // Fianchetto KID/Grunfeld
        {"d4", "Nf6", "c4", "c5", "d5", "e6", "Nc3", "exd5"},    // Modern Benoni
        {"d4", "Nf6", "c4", "c5", "d5", "b5"},                   // Benko Gambit
        {"d4", "Nf6", "c4", "c5", "Nf3", "cxd4", "Nxd4", "e6"},  // Symmetrical/Hedgehog
        {"d4", "Nf6", "c4", "d6", "Nc3", "e5"},                  // Old Indian Defense

        // --- Dutch Defense (1.d4 f5) ---
        {"d4", "f5", "g3", "Nf6", "Bg2", "g6"},                  // Leningrad Dutch
        {"d4", "f5", "g3", "Nf6", "Bg2", "e6"},                  // Classical/Stonewall Dutch
        {"d4", "f5", "c4", "Nf6", "Nc3", "e6"},                  // Dutch 2.c4
        {"d4", "f5", "Bg5", "h6", "Bh4", "g5"},                  // Hopton Attack

        // --- English Opening (1.c4) ---
        {"c4", "e5", "Nc3", "Nf6", "Nf3", "Nc6"},                // English Four Knights
        {"c4", "e5", "Nc3", "Nf6", "g3", "d5"},                  // English Reversed Dragon
        {"c4", "e5", "Nc3", "Nc6", "g3", "g6"},                  // English Botvinnik
        {"c4", "e5", "g3", "Nf6", "Bg2", "c6"},                  // English Keres
        {"c4", "c5", "Nc3", "Nc6", "g3", "g6"},                  // Symmetrical English
        {"c4", "c5", "Nf3", "Nf6", "d4", "cxd4"},                // Symmetrical Open
        {"c4", "Nf6", "Nc3", "e6", "e4", "d5"},                  // English Mikenas
        {"c4", "Nf6", "Nc3", "g6", "g3", "Bg7"},                 // English vs KID
        {"c4", "c6", "Nf3", "d5", "b3", "Nf6"},                  // English Caro-Slav
        {"c4", "e6", "Nc3", "d5", "d4", "Nf6"},                  // Agincourt -> QGD
        {"c4", "f5", "Nc3", "Nf6", "g3", "e6"},                  // Anglo-Dutch

        // --- Reti & Flank Openings (1.Nf3, 1.g3, 1.b3, 1.f4) ---
        {"Nf3", "d5", "g3", "Nf6", "Bg2", "c6"},                 // Reti Capablanca
        {"Nf3", "d5", "g3", "Nf6", "Bg2", "Bf5"},                // Reti London
        {"Nf3", "d5", "c4", "d4", "b4", "f6"},                   // Reti Advance
        {"Nf3", "d5", "c4", "e6", "g3", "Nf6"},                  // Neo-Catalan
        {"Nf3", "d5", "c4", "c6", "b3", "Bf5"},                  // Reti Slav
        {"Nf3", "Nf6", "g3", "g6", "Bg2", "Bg7"},                // King's Indian Double Fianchetto
        {"Nf3", "Nf6", "c4", "b6", "g3", "Bb7"},                 // Reti Queen's Indian
        {"Nf3", "Nf6", "c4", "c5", "Nc3", "Nc6"},                // Reti Symmetrical
        {"Nf3", "c5", "c4", "Nc6", "d4", "cxd4"},                // Reti -> Maroczy
        {"Nf3", "f5", "g3", "Nf6", "Bg2", "e6"},                 // Reti vs Dutch
        {"g3", "d5", "Bg2", "Nf6", "Nf3", "c6"},                 // Hungarian/Fianchetto
        {"g3", "e5", "Bg2", "d5", "d3", "Nf6"},                  // Reversed Modern
        {"b3", "e5", "Bb2", "Nc6", "e3", "Nf6"},                 // Nimzo-Larsen Attack e5
        {"b3", "d5", "Bb2", "Nf6", "e3", "c6"},                  // Nimzo-Larsen Attack d5
        {"f4", "d5", "Nf3", "Nf6", "e3", "g6"}                   // Bird's Opening
    };
    return BOOK;
}

} // namespace skyfury
