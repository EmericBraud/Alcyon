<p align="center">
  <img src="assets/logo.png" alt="Alcyon logo: a kingfisher diving toward the water" width="200">
</p>

# ♟️ Alcyon

High-Performance Chess Engine in C++

<sub>Formerly known as Chess26.</sub>

![Version](https://img.shields.io/badge/version-v8.1-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Language](https://img.shields.io/badge/language-C%2B%2B23-blue)

> Engine currently under active development.

## 💡 Project Overview

Alcyon is a complete UCI chess engine written from scratch in modern C++, combining a **NNUE neural network evaluation** with a classical alpha-beta search. Beyond gameplay, this project is a technical showcase of low-level C++ performance work: cache-friendly data layout, SIMD, lazy incremental evaluation, and empirical (SPSA) parameter tuning via [OpenBench](https://github.com/AndyGrant/OpenBench).

It supports the UCI protocol and connects to [lichess.org](https://lichess.org) via [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) — you can play against it live at **[lichess.org/@/Chess26_BOT](https://lichess.org/@/Chess26_BOT/all)**.

📖 **[Project wiki — emericbraud.github.io](https://emericbraud.github.io)** — write-ups of what
I learned building this engine: the techniques, the measurements behind them, and what did and
didn't work.

## ⚙️ Technologies & Core Concepts

- **Language:** C++23
- **Board Representation:** Bitboards, with magic-bitboard/PEXT sliding-piece attack generation
- **Search:** Multithreaded alpha-beta (negamax) with iterative deepening
- **Evaluation:** NNUE (default) with an incrementally-updated accumulator, and a legacy hand-crafted evaluation (HCE) build target
- **Tuning:** SPSA parameter tuning via OpenBench; Texel tuning for the HCE evaluation
- **Endgame:** Syzygy tablebase probing via [Fathom](https://github.com/jdart1/Fathom)
## 📊 Playing Strength

Matches against **Stockfish 8** (up to v7) and **Stockfish 13** (from v8)
(single-threaded, no pondering, `UHO_4060_v2` opening book,
[fastchess](https://github.com/Disservin/fastchess)):

| Version | Time control | Games | LOS † | Elo (vs SF8) | Elo (vs SF13) | Estimated CCRL * |
|---|---|---|---|---|---|---|
| v5.0 | 60s+0.2s | 300 | <0.01% | **-169 ± 29** | — | ~3258 |
| v5.1 | 60s+0.2s | 178 | <0.01% | **-124 ± 41** | — | ~3285 |
| v5.3 | 60s+0.2s | 126 | 3.2% | **-61 ± 34** | — | ~3322 |
| v5.4 | 60s+0.2s | 982 | 1.4% | **-27.3 ± 15.8** | — | ~3343 |
| v5.5 | 60s+0.2s | 1224 | 41.1% | -2.6 ± 13.9 | — | ~3357 |
| v6.0 | 60s+0.2s | 820 | 97.7% | +27.2 ± 15.9 | — | ~3375 |
| v6.1 | 60s+0.2s | 428 | **99.1%** | **+44.1 ± 19.6** | — | **~3385** |
| v6.2 | 60s+0.2s | 434 (partial) | **99.8%** | **+52.4 ± 21.7** | — | **~3390** |
| **v6.2 + v7.nnue** ‡ | 60s+0.2s | 400 | **>99.99%** | **+134.0 ± 24.2** | — | **~3439** |
| **v7** § | 60s+0.2s | 240 (partial) | **>99.99%** | **+150.7 ± 31.0** | — | **~3449** |
| **v8** ◊ | 10s+0.1s | 398 | 0.24% | — | **-51.9 ± 19.8** | **~3520** |

**v8** replaces most of the search with Stockfish's own mechanisms (4D
history with capture history, LMR in 1/1024 units from the second move, per-move
pruning, double/negative singular extensions and multicut, verified razoring,
eval-gated null move), then tunes 32 of their constants with SPSA on OpenBench
(144,810 games at 10s+0.1s). Before tuning it was already +49.4 ± 13.7 over v7.1;
the tuned values reached +87.8 ± 24.9 over v7.1 in self-play early in the run.
v7.1 itself only makes the NNUE inference match the trainer exactly (Elo-neutral).
Against Stockfish 12 (CCRL 3542) v8 scores +12.6 ± 21.8 (304 games, values at
86 % of the tune), consistent with the Stockfish 13 row.

◊ Measured on the Mac at 10s+0.1s, concurrency 10, against Stockfish 13 with its
original network (`nn-62ef826d1a6d`, [CCRL 40/40](https://computerchess.org.uk/4040/)
rating **3570**): 80 wins, 139 losses, 179 draws, SPRT [0, 10] rejected. Its CCRL
estimate is 3570 − 52 ≈ **3520**, read directly from a CCRL-rated opponent close
in strength, which makes it the most reliable figure in the table.

**v8.1** adds, on top of v8, the next round of Stockfish 14 search mechanisms
(ttPv, ProbCut, 4- and 6-ply continuation histories, root `failedHighCnt`
re-search) and a second and third SPSA tune. Each step was validated by a
self-play SPRT against the step before it, on OpenBench at 10s+0.1s:
tuned values n2 **+21 Elo** (vs the untuned mechanisms), tuned values n3
**+14 Elo** (vs n2), Stockfish-style `improving` about **+2 ± 3 Elo** (not
concluded, kept), and a quiescence search that reads the transposition-table
value as stand-pat and returns soft cutoffs **+9.8 Elo** (SPRT passed, 7,340
games). These gains overlap and each was measured against a different
baseline, so they are not summed here: **v8.1 has not been measured as a whole
against v8.0**, and the mechanisms themselves were never run against v8.0 on
their own. No new match against Stockfish was played, so the table above is
unchanged.

v6.0 was the first version **ahead of Stockfish 8** at this time control; v6.1
adds a learned time manager; v6.2 makes the network ~44% faster with an
identical search (+46.8 ± 19.2 Elo over v6.1 in self-play, see
[docs/vitesse-nnue.md](docs/vitesse-nnue.md)).

The **v7 network** (`data/nnue/v7.nnue`) is v5 retrained for ~20 GPU hours on
filtered Leela data (test80, five months, ~16 billion positions) and annealed. With
the v6.2 search unchanged it scores **+134 against Stockfish 8** (204 wins, 57
losses, 139 draws) and +123.5 ± 17.8 against v5 in direct self-play (800 games).
See [docs/reentrainement-long.md](docs/reentrainement-long.md).

`main` also includes the low-level NNUE optimisations of
[docs/vitesse-nnue-asm.md](docs/vitesse-nnue-asm.md) (incremental threat deltas,
NEON accumulator kernels, refresh tables): **+46 % nodes/s on Apple M-series and
+54 % on x86**, with an identical search (same bench node counts). Not yet
measured in games.

‡ Measured on a rented 64-core server (concurrency 30) rather than on the Mac.
v6.2 replayed there as a reference scored +25.2 ± 25.1, so the network alone is
worth about +109 Elo against Stockfish 8.

§ v7 = the v7 network plus the NNUE speed work below (`main` at fe9afc6). Same
server, but at concurrency 16 while a network training ran on the same machine,
stopped after 240 games (132 wins, 34 losses, 74 draws). All 7 time forfeits were
Stockfish 8's, most likely a side effect of the load: counting them as draws gives
about +139. Read it as "at least as strong as v6.2 + v7.nnue", not as a precise
measure of the speed gain.

† LOS — likelihood of superiority — is the probability that Alcyon is the
stronger engine (against SF8 up to v7, against SF13 for v8), from the decisive games only: `Φ((W−L)/√(2(W+L)))`. It answers
"could this gap be luck?" where the Elo column answers "how big is it?". At 41%
v5.5 is statistically indistinguishable from Stockfish 8; below 5% the gap is
real.

\* Up to v7, the CCRL column offset Stockfish 8's
[CCRL 40/15](https://ccrl.chessdom.com/ccrl/4040/rating_list_all.html) rating of
~3359 by the measured gap. Stockfish 8 stays the anchor, but the full gaps overstate
the spread: v8 is roughly +70 to +90 Elo over v7 in self-play, yet measures ~3520
directly against Stockfish 13, where the full SF8 gap predicted ~3590 or more.
Rows up to v7 therefore use **60 % of the measured gap** (3359 + 0.6 × Elo): the
order and the side of Stockfish 8 each version sits on are unchanged, only the
extremes are pulled in. The factor is an estimate fitted on one link of the chain;
the Elo columns are the raw measurements. It is **not a CCRL rating**: CCRL runs a longer time
control on different hardware, and the number inherits every caveat of the match
it comes from. Two of those caveats both point the same way — the reference
Stockfish 8 is built `ARCH=general-64`, without popcnt or prefetch, and the
matches run at concurrency 32, which costs Alcyon more speed than Stockfish (a
111 MB network against a few-kilobyte evaluation). Those biases were expected to
understate the engine; the v8 measurement against Stockfish 13 suggests the
large gaps were overstated instead.

**[docs/strength-measurements.md](docs/strength-measurements.md)** records every
match in full — what each version changed, the self-play SPRTs behind it, and the
measured biases. Including the negative results: a network trained on game
results lost 22 Elo, and annealing its weights won back 41.

## 🛠️ Build & Run

### Requirements

- A C++23-compatible compiler (tested with **g++** on Linux x86 and macOS ARM; not yet tested on Windows)
- CMake

### Build Instructions

```bash
git clone https://github.com/EmericBraud/alcyon.git
cd alcyon
make        # builds ./alcyon (NNUE + SPSA tuning enabled by default)
```

Other Makefile targets:

```bash
make nnue       # NNUE build only
make hce        # HCE-only build (NNUE disabled)
make test-nnue  # build NNUE + run the unit test suite
make test-hce   # build HCE + run the unit test suite
```

Run the engine (UCI protocol):

```bash
./alcyon
```

### Running Tests

```bash
ctest --test-dir build --output-on-failure
```

## 📝 License

This project is licensed under the MIT License.

### Dependencies

This project depends on:

- Fathom: a C project developed by jdart1 that helps probing Syzygy tablebases — https://github.com/jdart1/Fathom (MIT license)
- SFML (if `ENABLE_GUI` is set): a C++ GUI library developed by Laurent Gomila — https://github.com/SFML/SFML (Zlib license)
- Google Test — https://github.com/google/googletest (BSD-3-Clause license)

### Credits

I want to thank the [chessprogramming.org](https://www.chessprogramming.org/) community for sharing such precious information.
Thanks to the [OpenBench](https://github.com/andygrant/openbench) creators for sharing such an amazing SPSA tuning tool.
I also greatly used [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) to connect my UCI engine to lichess.org.
The [Texel](https://github.com/peterosterlund2/texel) tuning technique also greatly helped me improve the HCE function.
Alcyon's networks are trained on positions from [Leela Chess Zero](https://lczero.org/)'s self-play games: many thanks to the Lc0 project and its contributors for releasing their [training data](https://storage.lczero.org/files/training_data/) openly, and to [linrock](https://huggingface.co/linrock) for filtering and converting it into the test80 binpacks used to train the v7 network. The networks are trained with [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch).
Finally, thanks to the [Stockfish](https://github.com/official-stockfish/stockfish) and [Ethereal](https://github.com/AndyGrant/Ethereal) communities for developing and sharing such performant chess engines.

## 👨‍💻 Author

Emeric Braud
https://www.linkedin.com/in/emeric-braud-101239151/
