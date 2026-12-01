# Chess Engine — Progress Report

_Status as of 2026-12-01. Roadmap phases 1–6 of `chess_engine_planning.md` are complete; Phase 7 (optional) has not been started._

## Summary

| | |
|---|---|
| Roadmap phases done | **6 of 6 required** (Phase 7 is optional) |
| Tests | **206 passed, 1 skipped** (the skipped test needs a real Stockfish install) |
| Commits | 7, on local branch `main` (no GitHub remote; nothing pushed) |
| Python code | 6,682 lines total, of which 2,425 are tests |

## Line changes

The whole project was built in this session, so the net change is all additions. Lines deleted inside the history are from later fixes rewriting earlier code.

| Commit | Files | Added | Deleted |
|---|---:|---:|---:|
| Phase 1 — board, human vs human / engine, material search, PGN saving | 40 | 2,524 | 0 |
| Phase 2 — encoding, neural network, device selection, checkpoints | 5 | 387 | 0 |
| Phase 3 — PGN streaming, shard cache, training loop | 17 | 1,076 | 20 |
| Phase 3 review fixes, README, CLAUDE.md subagent rules | 6 | 257 | 29 |
| Phase 4 — engine uses the network | 11 | 650 | 25 |
| Phase 5 — learning from played games, evaluation, promotion | 11 | 1,220 | 19 |
| Phase 6 — analysis mode | 12 | 1,398 | 28 |
| **Total (committed)** | **62 files** | **7,512** | **121** |
| **Net** | | **+7,391** | |

The 40 files in Phase 1 include the 12 piece images and empty package/placeholder files. Also outside these numbers:

- **Discarded:** a Stockfish time-cap attempt (+31 / −6 lines) hung in testing and was removed; see "What's left".
- **Deleted before git existed:** the original `board.py` (~60 lines), the empty `rules.py`, and the 4 mismatched piece PNGs. You asked for these to be removed; they were never tracked in git.

Net lines by area:

| Area | Lines |
|---|---:|
| `engine/` (rules glue, search, encoding, model, network evaluator, config, scoring) | 904 |
| `training/` (datasets, training, fine-tuning, game store, matches) | 1,167 |
| `analysis/` (analyzer, report) | 513 |
| `gui/` (app, board view, panels, analysis screen, session) — code only | 1,490* |
| `tests/` | 2,407 |
| `main.py` (CLI) | 177 |
| Config files | 122 |
| Docs (README, CLAUDE.md, planning doc incl. Decisions Log) | 446 |
| `.claude/agents/` (5 subagent definitions) | 147 |

\* The `gui/` count of 18 files includes the 12 piece PNGs, which add no lines.

## What was completed and what it does

### Phase 1 — Playable board
- **Board:** a pygame board with click-to-move and drag-and-drop. It highlights the selected piece, legal destinations, the last move and a king in check.
- **Promotion:** a picker for Q/R/B/N.
- **Controls:** flip the board and choose White, Black or Random.
- **Modes:** Human vs Engine (difficulty easy, medium or hard) and Human vs Human (named players; optional auto-flip and live eval bar, both off by default).
- **Buttons:** New Game, Undo (vs. engine only), Resign, Offer/Claim draw, Flip, Analyze Game.
- **Game over:** detects checkmate, stalemate, threefold repetition, the 50-move rule, insufficient material, and the 75-move and fivefold rules.
- **Saving:** every finished game is saved as a PGN to `data/played_games/`, with date, mode, player and result headers.
- **Responsiveness:** the engine thinks in a background thread with a "thinking…" indicator.

### Phase 2 — Encoding and model
- **Board encoding:** 19 input planes, always from the side to move's point of view (Black's positions are mirrored).
- **Move encoding:** 4,168 move slots, with a round-trip test over every legal move.
- **Network:** a residual CNN (6 blocks, 64 channels) with a policy head and a value head. Illegal moves are masked out of the policy.
- **Hardware:** picks CUDA, MPS (Mac) or CPU automatically.
- **Checkpoints:** saved atomically and safe to load.

### Phase 3 — Training from datasets
- **`python main.py train --data data/datasets`:** streams PGN files of any size without loading them into memory.
- **Filters:** minimum Elo, skip opening plies, cap the number of games. Unfinished games, games with errors, null moves and chess variants are skipped.
- **Cache:** positions are stored in a compact form (145 bytes each), so re-training doesn't re-parse the PGNs. Changing a PGN rebuilds its cache and removes the stale one.
- **Loss:** policy cross-entropy plus value MSE.
- **Checkpoints:** each run saves a timestamped file plus `latest.pt`, and the next run resumes from it.
- **Measured:** the loss falls every epoch, on CPU and on MPS.

### Phase 4 — The engine uses the network
- **Search:** alpha-beta search uses the value head to score positions and the policy head to order moves. Positions are scored in batches and cached.
- **Fallback:** when no trained model exists, the engine uses material counting. A missing or corrupt checkpoint also falls back to material, with a short note in the GUI.
- **Model choice:** `auto` uses `best.pt`, else `latest.pt`, else material.
- **Responsiveness:** loading torch and the model happens off the main thread, so the GUI never freezes.

### Phase 5 — Learning from played games
- **`python main.py train --played`:**
  - fine-tunes on games you've played that haven't been trained on yet
  - uses a lower learning rate and mixes in dataset positions so the model doesn't forget
  - tracks trained games by content hash, so renaming, re-cloning and Windows line endings don't cause double-counting
  - marks games as trained only after the checkpoint is saved
- **"Train on my games" button:** appears after a game ends and runs fine-tuning in the background.
- **`python main.py evaluate --a X --b Y`:** model vs. model with random openings, each played with both colours. It reports W/D/L and promotes A to `best.pt` only if it scores above 55%, backing up the old `best.pt` first.
- **Safety:** only one training run can happen at a time (lock file), and closing the window mid-training saves nothing.

### Phase 6 — Analysis mode
- **`python main.py analyze game.pgn`:** labels every move Best, Excellent, Good, Inaccuracy, Mistake or Blunder from the win probability lost. It prints per-player accuracy using the Lichess per-move formula.
- **Mate rules:**
  - walking into mate → Blunder
  - letting a forced mate slip → at least Mistake
  - the mating move → Best
- **Backends:** the project's own engine or Stockfish. With `auto` it uses Stockfish if a path is set in `config.local.yaml`, otherwise the own engine.
- **Cache:** results are saved, so reopening a game is instant. Changing the label thresholds needs no re-analysis.
- **GUI review screen:**
  - eval bar, clickable eval graph, and a move list with coloured label pills
  - a "Best was …" arrow when the played move wasn't best
  - per-player accuracy and label counts
  - arrow-key navigation and a progress bar while analysing
- **Where to open it:** from the menu (last game, recent games, any PGN path) or from a game in progress (not saved; Back returns to the game).

## What's left

**Start here next time**
- **Stockfish search time cap doesn't work yet.** If Stockfish stops responding, analysis waits forever. A first attempt capped each search at `analysis.stockfish_max_time` (a time limit on the search plus a startup timeout). Its test uses a fake engine that answers the setup commands but never replies to searches. That test still hung past 60 s, so the attempt was discarded and nothing was committed. The cause hasn't been diagnosed. It may be that python-chess doesn't enforce the search time limit itself, or that shutting down the silent engine blocks. Next step: find where it blocks, and enforce the timeout ourselves if needed (e.g. a watchdog that kills the engine process).

**Needs your decision**
- **Git identity.** Your git user name and email aren't set, so commits have an automatic author.
- **GitHub remote.** None is configured, so nothing has been pushed.

**Not yet verified for real**
- No real Stockfish run: it isn't installed here, so that test is skipped.
- No run on the Windows PC: paths use `pathlib` and file replacement retries on Windows locks, but it hasn't been tested there.
- No trained model exists yet. Put a Lichess PGN in `data/datasets/` and run `train --data` to get one.

**Phase 7 (optional, from the roadmap)**
- MCTS search
- a self-play training loop
- opening-book ("Book") labels
- Brilliant, Great and Miss labels (a lost mate is currently flagged as at least Mistake)
- sounds and themes

**Known minor issues (low priority)**
- **Analysis depth limits:** at the own backend's depth 2, labels follow a shallow material search. For example, 3…a6 in the Ruy Lopez gets "Inaccuracy". A trained network or Stockfish fixes this.
- **Backups accumulate:** `best_prev_*.pt` files are never cleaned up.
- **Stale index entries:** if an untrainable game file is later edited, its old index entry stays behind.

## Subagents

| Subagent | Runs | How it did | Refine? |
|---|---:|---|---|
| **Plan** | 4 (Phases 3–6) | Very good. Each plan was followed almost as written. The Phase 4 plan measured real timings, and the Phase 6 plan's test positions all classified correctly. | No |
| **bug-reviewer** (2 early runs via general-purpose) | 5 | Excellent. Every run found real problems (at least 25 fixed in total), including a time-limit bug that made analysis non-deterministic and several thread races. | No |
| **gui-checker** | 4 | Excellent. Found user-visible bugs every run that the tests missed: disappearing messages, main-thread freezes, text overflow, the engine not loading after Analyze, and a broken mouse wheel. Overlaps a little with bug-reviewer. | Maybe tell it to skip logic bugs bug-reviewer covers |
| **training-checker** (1 run via general-purpose before it loaded) | 2 | Good. Confirmed the pipeline end to end with real numbers and found 2 minor issues (the lock wasn't refreshed on long runs, and `promoted_from` recorded the wrong name). | No |
| **analysis-checker** (1 run via general-purpose before it loaded) | 2 | Good. The real run checked every area and found 1 cosmetic bug. The early run took 8 minutes and checked code from before the fixes, so half its findings were already fixed; that was a scheduling mistake on my side. | Only start it after fixes land |
| **test-runner** | 6 | Reliable, but low value: it never found a failure, because I had always just run `pytest` myself. Its useful extras were double runs for flakiness and checking for stray files. | Yes — use only for flakiness/stray-file checks, or skip it when the suite was just run |
| **Explore** | 0 | Not needed: all the code was written and read in this session. | — |

Five subagent files are in `.claude/agents/`. You created `test-runner` and `bug-reviewer`; I added `gui-checker`, `training-checker` and `analysis-checker`. The additions are logged in the planning doc's Decisions Log.
