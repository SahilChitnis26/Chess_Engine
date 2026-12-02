# Chess Engine — Progress Report

_Status as of 2026-12-01. Roadmap phases 1–6 are complete. Phase 7 so far: MCTS search ("the Leela way") and training charts. Next: a stronger network. The full history of decisions is in the Decisions Log in `chess_engine_planning.md`._

## Summary

| | |
|---|---|
| Roadmap | **Phases 1–6 done**; Phase 7: MCTS ✓, training charts ✓, self-play next |
| Tests | **283 passed, 1 skipped** (the skip needs a real Stockfish install) |
| Commits | 14 on `main`. The first 13 are pushed to the private repo `SahilChitnis26/Chess_Engine`; 1 is local only |
| Engine in the GUI | **Material engine** until a trained model is promoted to `best.pt` |
| Best network result | `latest.pt` + MCTS: **77.5%** vs material depth 1, **22.5%** vs material depth 2 (0% under alpha-beta) |
| Code size | 8,310 lines of Python, of which 3,166 are tests |

## Line changes

| Work | Added | Deleted |
|---|---:|---:|
| Phases 1–6 (board, network, training, engine, learning, analysis) | 7,512 | 121 |
| Progress/planning docs, `auto` = promoted model only | 264 | 35 |
| Phase 7 — MCTS search and review fixes | 814 | 50 |
| Phase 7 — training charts and model graph (+ condensing these docs) | 1,010 | 222 |
| **Total** | **9,600** | **428** |
| **Net** | **+9,172** | |

By area (current lines): `engine/` 1,210 · `training/` 1,356 · `analysis/` 541 · `gui/` 1,493 · `viz/` 324 · `main.py` 220 · `tests/` 3,166. Not counted: a discarded Stockfish time-cap attempt (+31/−6), and the original `board.py`, `rules.py` and 4 PNGs you asked me to delete before git existed.

## What's done

| Phase | What you can do |
|---|---|
| 1 — Board | Play Human vs Engine (easy/medium/hard) or Human vs Human in a pygame GUI: click or drag to move, promotion picker, flip, undo, resign, draw offers and claims. All game-over rules are detected, and every game is saved as PGN to `data/played_games/`. |
| 2 — Network | 19-plane board encoding from the side to move's view, 4,168 move slots, and a ResNet (6 blocks × 64 channels) with policy and value heads. Picks CUDA, MPS or CPU automatically; checkpoints are saved atomically. |
| 3 — Training | `train --data`: streams PGNs of any size into a compact cache (145 bytes per position), with Elo, opening and game-count filters, and resumes from `latest.pt`. |
| 4 — Engine uses the net | The network scores positions in batches with a cache; it falls back to material if the model is missing or corrupt. `engine.model: auto` uses only a promoted `best.pt`. |
| 5 — Learning from your games | `train --played` and the "Train on my games" button fine-tune on new games only (tracked by content hash). `evaluate` plays model vs model and promotes above 55%. One training run at a time (lock file). |
| 6 — Analysis | `analyze game.pgn` and a GUI review screen: Best to Blunder labels, mate rules, Lichess-style accuracy, eval bar and graph, best-move arrows. Uses the own engine or Stockfish, and results are cached. |
| 7 — MCTS | PUCT search guided by the policy, evaluating 8 positions per batch (~1,580 playouts/s on MPS). Mirrored positions are searched identically. `search.algorithm: auto` uses MCTS with a network and alpha-beta for material. Works in games, `evaluate` (score ± error, ms/move) and analysis. |
| 7 — Training charts | Training writes `logs/run_<time>_<kind>.csv` live (every `metrics_every_batches` batches plus each epoch end). `python main.py watch` (in a second terminal) redraws total, policy and value loss every few seconds: raw points, a smoothed line, and epoch lines. It follows new runs automatically; `--run` picks an older one and `--save chart.png` saves an image. `python main.py viz-model` draws the network graph to `logs/model_graph.png` (or `.svg`), and prints Mac/Windows install steps if Graphviz is missing. |

**First training run** (Lichess Elite Nov 2025, 50k of 280k games, 4.45M positions, 2 epochs): policy loss 2.21, value loss 0.64. The policy is good, but the value head barely notices material, because strong players resign before being a queen down. That is why the network loses to the material bot at depth 2.

## What's left

**Needs your decision**
- **Promotion baseline.** `evaluate` compares against material at depth 1, where the network would already pass (77.5%). The GUI's medium engine is depth 2, where it scores 22.5%. I suggest `evaluation.depth: 2` and 40+ games.
- **Making the network stronger** (proposed; waiting for your go-ahead):
  1. Blend material into the value MCTS uses (a small design change; probably the biggest quick gain against the material bot).
  2. Train longer: all 280k games, 4–6 epochs, heavier value-loss weight. A few hours; watch it with `python main.py watch`.
  3. Value targets from Stockfish scores (needs a Stockfish download, which I'd show you first).
  4. A bigger network, once the targets are good.
- **Your 3 games from 2026-12-01** are untracked. By design played games are committed, so both machines can train on them. You asked to leave them out of the last push.

**Next**
- Self-play training (visit counts as policy targets).
- An MCTS-solver, so mates longer than one move are found and labelled.
- An optional `engine-strength` subagent for matches.
- Speed: bigger MCTS batches and fused batch norm (maybe 2–4×). A C rewrite isn't worth it, because ~65% of the time is already in the network.

**Still open**
- Stockfish time cap: a silent Stockfish makes analysis wait forever. The first fix hung in testing and was discarded; diagnose it with a watchdog.
- Not verified for real: a real Stockfish run, and the Windows PC.

**Low priority:** analysis treats a single repetition as a draw, `best_prev_*.pt` backups are never pruned, stale index entries stay after a game file is edited, Phase 7 extras (Book/Brilliant/Great/Miss labels, sounds, MCTS tree reuse), and GUI polish (show "MCTS N" in the side panel, cancel the draw-offer check when you move).

## Subagents

| Subagent | Runs | How it did | Refine? |
|---|---:|---|---|
| **Plan** | 5 | Very good. The plans were followed almost as written; the visualization plan settled every edge case up front. | No |
| **bug-reviewer** | 7 | Excellent. Every run found real bugs (31+ fixed), most recently a Windows pointer-file lock that would have silently disabled metrics, an incomplete `distutils` shim, and a watcher that could loop forever with no window. | No |
| **gui-checker** | 5 | Excellent. It found user-visible bugs the tests missed; the MCTS run was clean. | Maybe skip logic bugs bug-reviewer covers |
| **training-checker** | 3 | Good. It proved metrics don't change training (identical weights) and found 2 minor issues (a lagging chart title and an extra sync per batch). | No |
| **analysis-checker** | 3 | Good. It found the mate-in-one-only MCTS limit and a reused cancelled search. | Only start it after fixes land |
| **test-runner** | 6 | Reliable but low value: I always run `pytest` myself first. | Use only for flakiness or stray-file checks |
| **Explore** | 0 | Not needed: all the code was written in this session. | — |
