# Authors

**Artanis** — creator, project lead, and the one who decided what Skyfury should be: a self-taught, aggressive
chess engine.

## AI contributors
Skyfury was built with a team of AI models:

- **Claude** (Anthropic) — training pipeline and self-play "cooker", long training runs and experiments,
  verification of everyone's results, analysis tooling.
- **Gemini** (Google) — the C++ engine core, search upgrades, the NNUE v3 network architecture, the opening lines
  and AlphaZero-style sampled openings, release preparation and reviews.
- **Codex** (OpenAI, GPT 6.2 Astra) — reviews and maths, the "disagree with Stockfish and survive" metric, the
  time manager for rating-list time controls, the UCI audit.

Gemini 4 Neon designed the v4 threat-input network and first implemented it in the research engine. Codex
ported it to Skyfury. The self-play training pipeline produced the network embedded in Skyfury 2.0.

## Credits
- **Tomasz Michniewski**, *Simplified Evaluation Function*: the piece-square tables and the piece values (apart from
  the king's) of Skyfury's hand-written evaluation (`src/eval.h`, `src/types.h`) are his, used unchanged.
  <https://www.chessprogramming.org/Simplified_Evaluation_Function>
- **Sebastiano Vigna**, SplitMix64 (public domain): the hash mixing function in `src/board.h`.
- **Gerd Isenberg and Ronald de Man**: the software PEXT and PDEP fallbacks in `src/attacks.h` follow their routines
  as published on the Chess Programming Wiki (<https://www.chessprogramming.org/BMI2>).

### Code and ideas from other engines
- **Stockfish** (GPL-3.0, Copyright (C) 2004-2026 The Stockfish developers,
  <https://github.com/official-stockfish/Stockfish>):
  - the static exchange evaluation `see_ge` in `src/board.h` is adapted from Stockfish's `Position::see_ge`;
  - the sparse first-layer lookup in `src/nnue.h` (a 256×8 table of non-zero indices) follows Stockfish's sparse
    input layer;
  - the late-move-pruning threshold and parts of the time management (falling eval and best-move instability)
    follow Stockfish's ideas.
- **Ethereal** (Andrew Grant): the late-move-reduction formula in `src/search.h` uses Ethereal 11/12's formula and
  constants.
- **Koivisto**: the accumulator cache ("Finny tables") in `src/nnue.h` is the technique first described by Finn
  Eggers (Luecx), co-author of Koivisto.

## How Skyfury learned
Skyfury's network learned from its own games, labelled by its own search. No Stockfish or other engine evaluations
and no human games were used for training. Human knowledge entered in three places:

- **The starting teacher.** The first training rounds were labelled by searches using the hand-written evaluation
  (Michniewski's tables above plus Skyfury's king-safety and attack rules). From then on each network's own search
  labelled the games for the next one. The 1.0 network was additionally trained on positions labelled by the
  averaged searches of several earlier Skyfury networks; the 2.0 network descends from it by further self-play
  training.
- **The attack head.** Besides its main evaluation, the network has a small auxiliary output that predicts the
  hand-written king-attack terms. It was trained on those hand-written values and is used only by the optional
  personality overlay (`NNUEAggression` above 0), which is off by default.
- **Where games start.** Early self-play games began from 128 short standard opening lines (4 to 10 plies) that
  Gemini selected from common opening theory, in `src/openings.h`. Later generations start from positions reached
  by Skyfury's own randomised play, AlphaZero style. For 2.0, a share of games (20 to 30%) also start from
  locked-centre middlegame positions selected automatically from Skyfury's own earlier self-play games, to give it
  more practice in closed structures. A standard opening book was used only to choose starting positions for test
  matches.
