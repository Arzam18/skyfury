# Skyfury

**Skyfury** is a self-taught NNUE chess engine created by Artanis. It is built to play dynamic, aggressive chess,
and its neural network was trained only on its own self-play games, labelled by its own search: no Stockfish or
other engine evaluations and no human game databases. [AUTHORS.md](AUTHORS.md) describes exactly how training was
started (a hand-written evaluation and a set of standard opening lines).

## What's new in 2.0

Skyfury 2.0 embeds a v4 NNUE network trained by self-play. Alongside its piece-square inputs, it encodes up to
16 attacks on enemy pieces per side. Each input identifies the attacking piece type, the target piece type and
square, and whether the target is undefended. A 64-unit layer processes these inputs and adds its output to the
second layer of the existing network. Skyfury detects the network format automatically when loading an
`EvalFile`, including v3 networks from Skyfury 1.0.

Our own calibration (not an official rating) puts Skyfury 2.0 at about 3480 on the CCRL Blitz scale: 1,000 games of
the release `vnni` build at 60+0.6 against Invictus r382, Priessnitz 2.0, Frozenight 6.0.0, Smallbrain 7.0 and
Patricia 5.0. Against the three opponents also used for 1.0, under the same conditions, it measured 3478, against
1.0's 3352.

## Engine capabilities and limitations

- **Protocol:** UCI.
- **Embedded network:** the default network (`nets/skyfury-net.npz`) is compiled into the executable, so no
  separate network file is needed. Another Skyfury-format network can be loaded with `EvalFile` (see below).
- **Single-threaded:** Skyfury searches on 1 thread and has no `Threads` option.
- **No pondering:** there is no `Ponder` option; disable pondering in your GUI. If a GUI sends `go ponder` anyway,
  Skyfury searches until `ponderhit` or `stop` and then answers with the best move so far.
- **Supported `go` parameters:** `wtime`/`btime`/`winc`/`binc` (sudden death and increment), `movestogo` (periodic
  controls such as 40/15), `movetime`, `depth`, `nodes`, `infinite`, `searchmoves`, and `stop`. If none of the
  `searchmoves` moves is legal (or the list is empty), Skyfury says so in an `info string` and searches all moves.
  `go mate` is not supported (the search runs as if it were absent).

## Which binary should I use?

Skyfury needs a 64-bit x86 CPU with AVX2. The `avx2`, `bmi2` and `vnni` builds target the `x86-64-v3` instruction set
(AVX2, FMA, BMI1, LZCNT, MOVBE, F16C), which Intel Haswell (2013) or newer and AMD Zen or newer provide; `vnni` also
needs AVX-VNNI, and the `avx512` build targets `x86-64-v4` with AVX-512 VNNI. On a virtual machine,
make sure the guest exposes these CPU features.

| Binary | Instruction set | Use it on |
|---|---|---|
| `skyfury-<version>-vnni.exe` | `x86-64-v3` + AVX-VNNI | Intel 12th gen (Alder Lake) or newer, AMD Zen 5. Same network arithmetic as all our testing; the build we calibrated. |
| `skyfury-<version>-avx512.exe` | `x86-64-v4` + AVX-512 VNNI | Intel Ice Lake / Sapphire Rapids or newer servers, AMD Zen 4 or newer. |
| `skyfury-<version>-bmi2.exe` | `x86-64-v3` | Intel Haswell or newer, AMD Zen 3 or newer. |
| `skyfury-<version>-avx2.exe` | `x86-64-v3` without BMI2 | Any of the above, including AMD Zen 1/2 (slow `pext`). |

The `vnni` and `avx512` builds compute the network with the exact integer arithmetic it was tested with. The `bmi2` and
`avx2` builds use a slightly coarser approximation of the 2.0 network (about 3 cp different on average; slightly
weaker at equal nodes in our tests). If your CPU supports `vnni` or `avx512`, use that; if you are unsure, use the
`avx2` build. A build for the wrong CPU may stop with an "Illegal instruction" error; it never plays wrong moves.

Release downloads are zip files containing the executables, `LICENSE`, `THIRD_PARTY_NOTICES.txt` (notices for the
runtime libraries linked into the Windows binaries), `AUTHORS.md` and this README. The network file is attached to each release
as well.

## Building from source

Skyfury needs a C++20 compiler (GCC), GNU make and zlib, on an x86-64 CPU with AVX2.

### Windows (MSYS2 UCRT64)

```bash
pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-zlib mingw-w64-ucrt-x86_64-make make
mingw32-make            # from cmd.exe/PowerShell with C:\msys64\ucrt64\bin on PATH, or `make` in an MSYS2 shell
```

### Linux (x86-64)

```bash
sudo apt install g++ make zlib1g-dev      # Debian/Ubuntu; Fedora: sudo dnf install gcc-c++ make zlib-devel
make
```

### macOS

Untested. Intel Macs may build with Homebrew GCC (`make CXX=g++-14`). Apple Silicon Macs are not covered by the upstream x86 release targets.

### Android ARM64 (NEON + DotProd port)

This fork includes an Android ARM64 implementation of the NNUE inference path using AArch64 NEON, with SDOT acceleration when the compiler target enables DotProd. Build it with Android NDK r27c (API 24) and the repository's embedded network:

```bash
make android-neon CXX=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++
```

The build expects `nets/skyfury-net.npz` to be present in the repository. It is embedded in the executable, so no separate network file is required at runtime. This Android target is distinct from the x86 `release` targets below.

### Build options

- `make release` builds the three `x86-64-v3` release binaries (`avx2`, `bmi2` and `vnni`, stripped);
  `make release-avx512` adds the AVX-512 + VNNI build (Intel Ice Lake / Sapphire Rapids, AMD Zen 4 or newer). We
  checked the AVX-512 code on an AMD Zen 4 machine: same bench node count and evaluations as the `vnni` build.
- `make -B VERSION=2.0.1` sets the version reported in `id name` and in release file names (`-B` forces the rebuild
  that a version change needs).
- The network embedded by default is `nets/skyfury-net.npz`. To embed another one, or none (the engine then uses
  the hand-written fallback evaluation until `EvalFile` is set), force a rebuild:
  ```bash
  make -B EMBED_NET=/path/to/network.npz
  make -B EMBED_NET=
  ```
- `make pgo` builds with profile-guided optimisation for this machine. The gain depends on compiler and CPU and can
  be zero. On Windows keep the checkout path short; very long paths silently disable the profile.
- Quick check after building:
  ```bash
  ./skyfury perft
  ./skyfury bench            # depth 10 by default; "./skyfury bench 12" or "--depth 12" for another depth
  ```
  With the embedded 2.0 network, the depth-10 bench searches **301,696 nodes** on the `vnni` and `avx512`
  release builds (and native AVX-VNNI builds) and **326,540 nodes** on both the AVX2 and BMI2 release builds. With the 1.0 network, the same builds
  search **325,954** and **362,494** nodes respectively. The VNNI path quantises the network differently.

## UCI options

| Option | Type | Default | Range | Description |
|---|---|---|---|---|
| `Hash` | spin | `64` | `1`–`2048` | Transposition table size in MB. |
| `EvalFile` | string | `<empty>` | path / `<empty>` / `none` | Network file. `<empty>` (or `default`) uses the embedded network; `none` uses the hand-written fallback evaluation. The file must be a Skyfury-format `.npz` network (float32 arrays in C order, as saved by NumPy by default); an invalid or damaged file is rejected with an `info string` and the current network stays in use. The special values (`<empty>`, `default`, `none`) are case-insensitive. |
| `Contempt` | spin | `60` | `0`–`500` | How much Skyfury dislikes draws, in centipawns: it scores a draw as this much worse than equal for itself. Always active. |
| `QuietChecks` | check | `true` | `true`/`false` | Include quiet checking moves in the quiescence search. |
| `NNUEAggression` | spin | `0` | `0`–`200` | Strength (`0`–`2.0×`) of the asymmetric personality overlay added to the network evaluation. `0` (default, the tested setting) uses the pure self-taught network. |
| `Aggression` | spin | `100` | `0`–`500` | King-attack weight of the personality overlay and the hand-written evaluation (`100` = 1.0×). No effect while `NNUEAggression` is `0` and a network is loaded. |
| `Caution` | spin | `70` | `0`–`200` | Own-king-safety weight of the overlay and the hand-written evaluation. No effect while `NNUEAggression` is `0` and a network is loaded. |
| `OwnPawn` | spin | `85` | `50`–`150` | Value of Skyfury's own pawns in the overlay and the hand-written evaluation. No effect while `NNUEAggression` is `0` and a network is loaded. |
| `OwnQueen` | spin | `960` | `700`–`1200` | Value of Skyfury's own queen in the overlay and the hand-written evaluation. No effect while `NNUEAggression` is `0` and a network is loaded. |
| `UsePawnCorrHist` | check | `false` | `true`/`false` | Experimental pawn-structure correction history. |
| `Move Overhead` | spin | `10` | `0`–`5000` | Extra milliseconds held back from the clock on every move, for slow GUIs, busy machines or network play. Raise it if you see time losses at very short time controls. |
| `EvalCache` | check | `true` | `true`/`false` | Cache network evaluations by position, for speed. |
| `SacrificeSearch` | check | `false` | `true`/`false` | Experimental: orders losing captures among the quiet moves instead of last, and exempts pawn levers from shallow SEE pruning. |
| `DrawAware` | check | `false` | `true`/`false` | Experimental: lowers Skyfury's own score by `Contempt` times the network's predicted draw probability. Needs a network with a draw head; the embedded 2.0 network has none, so this option has no effect with it. |
| `DrawWeight` | spin | `100` | `0`–`400` | Size of the `DrawAware` adjustment, in percent of `Contempt`. No effect while `DrawAware` is off. |

Spin values outside the range are clamped to it.

## Authors and credits

See [AUTHORS.md](AUTHORS.md).

## Contact

Bug reports and questions: please open an issue on the GitHub repository.

If you believe Skyfury uses your code or data without proper credit, or have any licensing concern, please open an
issue or email **playsartanis@gmail.com**. I will look into it and fix credits promptly.

## License

Copyright (C) 2026 Artanis

Skyfury is free software: you can redistribute it and/or modify it under the terms of the **GNU General Public
License** as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version.

Skyfury is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
details.

You should have received a copy of the GNU General Public License along with this program in [LICENSE](LICENSE).
If not, see <https://www.gnu.org/licenses/>.

The neural network `nets/skyfury-net.npz` is part of Skyfury and is covered by the same license. It is distributed
as float32 weights, the same form in which it is trained and modified.

The Windows release binaries also contain parts of the MinGW-w64 runtime, winpthreads, zlib and the GCC runtime
libraries; their notices are in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
