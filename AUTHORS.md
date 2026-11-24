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

## Credits
- **Tomasz Michniewski**, *Simplified Evaluation Function*: the piece values and piece-square tables of Skyfury's
  hand-written evaluation (`src/eval.h`, `src/types.h`) are his, used unchanged.
  <https://www.chessprogramming.org/Simplified_Evaluation_Function>
- **Sebastiano Vigna**, SplitMix64 (public domain): the hash mixing function in `src/board.h`.

## How Skyfury learned
Skyfury's network learned from its own games, labelled by its own search. No Stockfish or other engine evaluations
and no human games were used for training. Human knowledge entered in three places:

- **The starting teacher.** The first training rounds were labelled by searches using the hand-written evaluation
  (Michniewski's tables above plus Skyfury's king-safety and attack rules). From then on each network's own search
  labelled the games for the next one. The network that ships was additionally trained on positions labelled by the
  averaged searches of several earlier Skyfury networks.
- **The attack head.** Besides its main evaluation, the network has a small auxiliary output that predicts the
  hand-written king-attack terms. It was trained on those hand-written values and is used only by the optional
  personality overlay (`NNUEAggression` above 0), which is off by default.
- **Where games start.** Early self-play games began from 128 short standard opening lines (4 to 10 plies) that
  Gemini selected from common opening theory, in `src/openings.h`. Later generations start from positions reached
  by Skyfury's own randomised play, AlphaZero style. A standard opening book was used only to choose starting
  positions for test matches.
