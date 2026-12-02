# Chess Engine — Planning Document

> **For Claude Code:** This file lives in the root of the chess engine project. Read it fully before making changes. Build the project in the phases listed under **Roadmap**, finishing and testing each phase before starting the next. When a decision isn't covered here, pick the simplest option that works and note it under **Decisions Log** at the bottom of this file.

---

## 1. Goals

The engine must provide four core features:

1. **Playable board** — a graphical chessboard where a human can play against the engine.
2. **Learning neural network** — a network that improves from (a) games played against it and (b) training datasets (PGN files) the user supplies.
3. **Human vs. human mode** — two people play each other on the same board, and the engine learns from their games.
4. **Analysis mode** — after any game, the engine reviews every move and labels it (Best, Good, Inaccuracy, Mistake, Blunder, etc.), similar to chess.com's Game Review.

### Non-goals (for now)
- Online/network multiplayer
- Opening books, endgame tablebases
- Beating strong engines — correctness and a working learning loop come first

---

## 2. Tech Stack

| Purpose | Library | Notes |
|---|---|---|
| Rules, move generation, PGN/FEN | `python-chess` | Do **not** write custom move generation; rely on this for legality, check/mate, draws. |
| GUI | `pygame` | Board, pieces, drag-and-drop or click-to-move, side panel. |
| Neural network | `torch` (PyTorch) | Must run on CPU; use CUDA (PC) or MPS (Mac) automatically if available. |
| Numerics | `numpy` | Board encoding. |
| Optional reference engine | Stockfish binary | Optional backend for analysis mode only (see §7). |
| Testing | `pytest` | |

Python 3.10+. Pin versions in `requirements.txt`.

### Cross-platform requirement
The project is developed on **both a MacBook and a Windows PC**, kept in sync with **Git and GitHub**. Therefore:
- Use `pathlib` for all paths; never hard-code `/` or `\`.
- Device selection must handle `cuda`, `mps`, and `cpu`.
- Each machine creates its own virtual environment (`.venv/`) from `requirements.txt`; the venv is never committed.
- Add a `.gitattributes` with `* text=auto` so line endings don't cause noisy diffs between Mac and Windows.
- Machine-specific settings (Stockfish path, device override) go in `config.local.yaml`, which is gitignored and overrides `config.yaml`. Commit a `config.local.example.yaml` showing the available keys.

### Git and GitHub
- Commit after each working step with a short, descriptive message; don't commit code that fails tests.
- Keep `.gitignore` up to date. At minimum it ignores:
  ```
  .venv/
  __pycache__/
  *.pyc
  .pytest_cache/
  config.local.yaml
  data/datasets/
  data/cache/
  models/*.pt
  .DS_Store
  ```
- **Never commit large files** (PGN datasets, processed caches, model checkpoints). GitHub rejects files over 100 MB and bloats the repo history even for smaller ones. If checkpoints need to move between machines, use Git LFS for `best.pt` only, or copy them manually.
- Played games in `data/played_games/` are small PGNs and may be committed, so both machines can train on them.
- The README explains setup on a fresh machine: clone, create the venv, install requirements, copy `config.local.example.yaml` to `config.local.yaml`, run `pytest`.

---

## 3. Project Structure

```
chess_engine/
├── chess_engine_planning.md   # this file
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── config.yaml                # shared settings: paths, hyperparameters, GUI settings
├── config.local.example.yaml  # template for per-machine settings (copy to config.local.yaml)
├── main.py                    # entry point / CLI
├── engine/
│   ├── __init__.py
│   ├── encoding.py            # board -> tensor, move <-> index
│   ├── model.py               # neural network definition
│   ├── search.py              # search using the network (alpha-beta or MCTS)
│   └── player.py              # Engine class: choose_move(board), evaluate(board)
├── training/
│   ├── __init__.py
│   ├── dataset.py             # PGN loading, PyTorch Dataset
│   ├── train.py               # training loop
│   ├── game_store.py          # saves played games for later learning
│   └── self_play.py           # (later phase) engine vs. engine games
├── analysis/
│   ├── __init__.py
│   ├── analyzer.py            # per-move evaluation and classification
│   └── report.py              # summary: accuracy %, counts per category
├── gui/
│   ├── __init__.py
│   ├── app.py                 # main loop, mode switching
│   ├── board_view.py          # drawing board, pieces, highlights
│   ├── panels.py              # move list, eval bar, buttons
│   └── assets/                # piece images (free/open-licensed set)
├── data/
│   ├── datasets/              # user-supplied PGN files go here
│   └── played_games/          # games played in the app, saved as PGN
├── models/                    # checkpoints (latest.pt, best.pt, dated versions)
└── tests/
```

---

## 4. Feature 1 — Playable Board

### Requirements
- 8×8 board rendered with pygame, with piece images.
- Click-to-move **and** drag-and-drop.
- Highlight: selected piece, legal destination squares, last move, king in check.
- Pawn promotion picker (Q/R/B/N).
- Flip board button; choose to play White or Black.
- Side panel: move list in SAN, whose turn it is, game result.
- Buttons: New Game, Undo (vs. engine only), Resign, Offer/claim draw, Flip, Analyze Game.
- Game-over detection via `python-chess`: checkmate, stalemate, threefold repetition, 50-move rule, insufficient material.
- Engine moves run in a background thread so the GUI doesn't freeze; show a "thinking…" indicator.

### Modes (selected from a start menu)
1. Human vs. Engine
2. Human vs. Human (§6)
3. Analysis (§7) — load the last game or any PGN

### Acceptance criteria
- Every legal move can be made; no illegal move can be made.
- Castling, en passant, and promotion work for both colors.
- Every finished game is saved as PGN to `data/played_games/` with headers (date, mode, players, result).

---

## 5. Feature 2 — Neural Network

### 5.1 Board encoding (`encoding.py`)
- Input: tensor of shape `(planes, 8, 8)`.
  - 12 planes: one per piece type per color.
  - Extra planes: side to move, castling rights (4), en passant square, halfmove clock (normalized).
- Always encode from the perspective of the side to move (flip the board for Black) so the network learns one perspective.
- Move encoding: map every move to an index. Simple option: `from_square * 64 + to_square` (4096 outputs) plus handling for underpromotions. Document whichever scheme is chosen.

### 5.2 Model (`model.py`)
Two-headed network:
- **Body:** small residual CNN (start with ~6 residual blocks, 64 channels — keep it small enough to train on a laptop).
- **Policy head:** probability over moves (illegal moves masked out before softmax).
- **Value head:** single number in `[-1, 1]` (tanh) = expected outcome for side to move.

Model size and hyperparameters live in `config.yaml`.

### 5.3 Search (`search.py`)
- Start with **alpha-beta (negamax) search** to a small fixed depth, using the value head as the leaf evaluation and the policy head for move ordering.
- Later phase (optional): replace or add **MCTS** (AlphaZero-style PUCT) using both heads.
- Configurable thinking time / depth so difficulty can be adjusted.
- Until a model is trained, fall back to a simple material-count evaluation so the engine is playable from day one.

### 5.4 Learning from datasets (`dataset.py`, `train.py`)
- User drops PGN files into `data/datasets/`.
- Parse each game into training positions with:
  - **Policy target:** the move actually played.
  - **Value target:** final game result from that position's side-to-move perspective (+1 / 0 / −1).
- Options: filter by minimum player rating (if PGN has Elo headers), skip the first N opening moves, cap number of games.
- Large files must be streamed, not loaded fully into memory. Cache processed positions to `data/cache/` (e.g., `.npz` shards) so re-training doesn't re-parse PGNs.
- Loss = cross-entropy (policy) + MSE (value). Adam optimizer. Log loss per epoch.
- Save checkpoints to `models/` with a timestamp; keep `latest.pt`.

### 5.5 Learning from games played in the app (`game_store.py`)
- Every completed game (vs. engine or human vs. human) is saved to `data/played_games/`.
- A "Train on my games" command fine-tunes the current model on these saved games, using the same pipeline as §5.4.
- Track which games have already been trained on (e.g., a small JSON index) so they're not double-counted.
- Use a lower learning rate for fine-tuning and optionally mix in dataset positions to avoid the model forgetting what it learned (catastrophic forgetting).
- Note: learning from a handful of games will barely change a network. That's expected; the pipeline just needs to work correctly.

### 5.6 Evaluating progress
- `python main.py evaluate --a models/new.pt --b models/best.pt --games 20` plays the two models against each other and reports win/draw/loss.
- Promote a new model to `best.pt` only if it scores above a configurable threshold (e.g., 55%).

---

## 6. Feature 3 — Human vs. Human with Learning

- Same board, both sides controlled by clicks; board optionally auto-flips each turn.
- Player names entered at start (saved to PGN headers).
- Engine does **not** play moves in this mode, but can optionally show a live eval bar (toggle, off by default so it doesn't help either player).
- On game end, the game is saved and queued for training (§5.5).
- Option to train immediately after the game, or batch later via CLI.

---

## 7. Feature 4 — Analysis Mode

### 7.1 Behaviour
- Load the just-finished game or any PGN.
- For each move, compute the position's evaluation **before** and **after** the move, plus the engine's best move.
- Classify the move by how much winning chance the player lost.
- Display: navigate moves with arrow keys/buttons, eval bar, eval graph across the game, label + icon on each move, an arrow showing the engine's best move when the played move wasn't best.
- Summary at the end: accuracy % per player and count of each category.

### 7.2 Evaluation backend — configurable
The project's own network will be weak for a long time, so analysis based only on it will give unreliable labels. Support two backends selected in `config.yaml`:
- `own` — uses this project's network + search.
- `stockfish` — uses a local Stockfish binary via `chess.engine` (this is what sites like chess.com use for review). Default to this if a Stockfish path is configured; fall back to `own` otherwise.

### 7.3 Classification
Convert evals to win probability rather than using raw centipawns, so a 200 cp drop in an equal position is treated as worse than a 200 cp drop when already up 10 pawns. Use a logistic conversion, e.g.

$$
W(\text{cp}) = \frac{1}{1 + e^{-0.00368 \cdot \text{cp}}}
$$

and define the loss for a move as

$$
\Delta W = W(\text{best move}) - W(\text{played move})
$$

from the mover's perspective. Starting thresholds (tune later, keep in `config.yaml`):

| Label | Condition |
|---|---|
| Best | played move = engine's best move |
| Excellent | ΔW < 0.02 |
| Good | 0.02 ≤ ΔW < 0.05 |
| Inaccuracy | 0.05 ≤ ΔW < 0.10 |
| Mistake | 0.10 ≤ ΔW < 0.20 |
| Blunder | ΔW ≥ 0.20 |
| Book (optional, later) | move matches a known opening line |

Mate scores must be handled explicitly (missing a forced mate, walking into mate). Optional later categories: Brilliant, Great, Miss.

**Accuracy %:** average a per-move score derived from ΔW (e.g., 100 for ΔW = 0, decaying toward 0 as ΔW grows); document the exact formula in code.

### 7.4 Performance
- Analysis runs in a background thread with a progress bar.
- Cache results so reopening the same game is instant.

---

## 8. CLI Commands (`main.py`)

```
python main.py play                       # launch GUI (start menu)
python main.py train --data data/datasets # train from PGN datasets
python main.py train --played             # fine-tune on games played in the app
python main.py analyze path/to/game.pgn   # print analysis report in terminal
python main.py evaluate --a X --b Y       # model vs. model match
```

---

## 9. Roadmap (build in this order)

**Phase 1 — Board & rules**
GUI board, both human modes working (human vs. human + human vs. a random/material-eval engine), PGN saving. Tests for special moves.

**Phase 2 — Encoding & model**
`encoding.py` with round-trip tests (move → index → move), `model.py` with a forward-pass test on a random board, device selection.

**Phase 3 — Training from datasets**
PGN streaming, caching, training loop, checkpoints. Verify loss decreases on a small sample PGN.

**Phase 4 — Engine uses the network**
Alpha-beta search with the value head and policy ordering. Plug into the GUI. Difficulty setting.

**Phase 5 — Learning from played games**
Game store, training index, fine-tune command, model-vs-model evaluation and promotion.

**Phase 6 — Analysis mode**
Stockfish + own backends, classification, review UI, eval graph, summary report.

**Phase 7 — Optional improvements**
MCTS, self-play training loop, opening book labels, Brilliant/Great/Miss categories, sounds, themes.

---

## 10. Testing

- `tests/test_rules.py` — castling, en passant, promotion, all game-over conditions.
- `tests/test_encoding.py` — encoding shape, perspective flip, move-index round trip for every legal move in several positions.
- `tests/test_model.py` — forward pass shapes, illegal-move masking.
- `tests/test_training.py` — one training step on a tiny PGN runs and loss is finite.
- `tests/test_analysis.py` — known positions: a blunder is labeled Blunder, the best move is labeled Best, mate handling.

---

## 11. Coding Conventions

- Type hints on all functions; short docstrings.
- Keep GUI code separate from engine/training logic (engine must be usable without pygame).
- All tunable numbers live in `config.yaml`, not scattered in code.
- Use `logging`, not bare `print`, in engine/training code.

---

## 12. Open Questions

- Default model size vs. training speed on the available hardware — revisit after Phase 3.
- Whether to use alpha-beta only or move to MCTS (Phase 7).
- Which PGN datasets to start with (e.g., downloads from the Lichess open database).

---

## 13. Current Work (as of 2026-12-01)

_Claude Code: keep this section current. It records what is in progress and the decisions behind it._

### Status
- Phases 1–6 are complete and pushed to the private GitHub repo `SahilChitnis26/Chess_Engine`. Later commits (the `auto` model change and these doc updates) are local on `main` until the user asks to push. `PROGRESS.md` has the full summary.
- **Phase 7 — MCTS (the "Leela way"), chosen by the user: done and committed** (reviewed by bug-reviewer, gui-checker and analysis-checker; all fixes in). Next: a stronger value head and self-play.

### First training run and why we're switching to MCTS
- Dataset: Lichess Elite Database, Nov 2025 (`data/datasets/lichess_elite_2025-11.pgn`, 280k games, players 2500+ vs 2300+, approved download from database.nikonoel.fr). First run capped at 50k games / 2 epochs via `config.local.yaml` (gitignored) → `models/latest.pt`. Policy loss 8.3 → 2.21, value loss 0.67 → 0.64.
- Result: `evaluate` vs the material engine at depth 2 → **0–20**, not promoted.
- Diagnosis (not a code bug): the **policy head is good** (prefers e4/d4, answers e5/c5, Bb5/Bc4 in the Italian), but the **value head is weak**. Alpha-beta ranks moves by value only, so depth-2 minimax amplifies value noise (depth 1 plays 1.e4, depth 2 plays 1.b3) and has no tactical safety net (network quiescence is 0).
- Options discussed: (1) hybrid network value + material with material quiescence (Stockfish-style safety net), (2) policy top-k pruning, (3) longer training on all games, (4) MCTS as in Leela/AlphaZero. **The user chose MCTS (4).**
- Comparison that drove the choice: Stockfish/Torch = deep alpha-beta + tiny fast NNUE trained on engine-search scores; Leela = MCTS + large policy/value net trained by self-play, where the policy decides what to search and many evaluations are averaged instead of trusting one noisy minimax value.

### Done today (committed)
- `engine.model: auto` now uses **only a promoted `models/best.pt`, else the material engine**; an unpromoted `latest.pt` is no longer used automatically (`engine.model: latest` selects it explicitly). The GUI therefore plays the material engine until a trained model wins its `evaluate` match.

### MCTS implementation (committed, plan from the Plan subagent)
- `engine/mcts.py`: PUCT search (c_puct 1.5, FPU reduction 0.3), edge statistics stored in the parent from the chooser's view, twofold repetition inside the tree = draw (never at the root), root mate-in-1 shortcut, single-legal-move shortcut, most-visits move choice (ties → Q, then prior), Dirichlet noise and temperature for self-play only, smart pruning, batched leaf evaluation with virtual loss (batch 8; batch 1 = exact sequential MCTS), no tree reuse in v1. Measured ~1,580 playouts/s on MPS at batch 8 (≈270/s at batch 1); with `latest.pt` it now plays 1.e4 (visits e4 197, d4 44).
- `SearchResult` gained `visits` and `algorithm`.
- Config: `search.algorithm: auto` (MCTS when a network is loaded, alpha-beta for material) | alphabeta | mcts; `search.mcts` block; difficulty playouts easy 50 / medium 400 / hard 2000 (time-capped); `evaluation.playouts: 200`; `analysis.own_algorithm: auto`, `analysis.own_playouts: 400`.
- `Engine(..., algorithm=, playouts=)` routes `search`/`evaluate` to MCTS or alpha-beta; name shows "MCTS N".
- `evaluate`: new flags `--algorithm-a/--algorithm-b/--playouts/--depth-b`; summary reports score ± standard error and average ms/move per side; promotion metadata records the algorithm.
- Own analysis backend: with MCTS it searches every position with fixed playouts (deterministic, cacheable) and reuses the after-move search as the next ply's before-move search; `cache_id` includes the MCTS parameters (alpha-beta caches unaffected).
- Tests: `tests/test_mcts.py` (42 tests, fake evaluator with material values), all passing; full suite 248 passed, 1 skipped. The mirror test first failed from tie-breaking (python-chess orders moves differently in a colour-mirrored position); fixed with side-relative move order, after confirming that with a canonical order both searches match exactly.
- **Strength (20 games each, `latest.pt`, 200 playouts):** vs material depth 1 **+15 =1 −4 (77.5% ± 9.2%)**; vs material depth 2 **+3 =3 −14 (22.5% ± 8.5%)** — up from 0–20 under alpha-beta. ~110 ms/move.

### Open issues / next steps
1. **Promotion baseline (needs the user's decision):** `evaluate` compares against material at `evaluation.depth: 1`, where the MCTS net already scores 77.5%, but the GUI's medium material engine is depth 2, where it scores 22.5%. Promoting now would make the medium engine weaker. Options: raise `evaluation.depth` to 2 (and use ≥ 40 games), or promote and accept it.
2. **Improve the value head** (it limits both searches): train on all 280k games and more epochs, then re-run `evaluate` against material depth 2. Only a model that wins its match becomes `best.pt` and replaces the material engine in the GUI.
3. **Self-play training** (Leela's other half): MCTS games with noise/temperature, policy targets from visit counts (sparse top-K soft targets in the dataset format, soft cross-entropy in `train.py`), value targets from results, written to `data/selfplay/`.
4. **MCTS-solver:** MCTS only reports a forced mate when it's mate in one (deeper mates come back as Q ≈ ±1, so analysis's mate labels only fire for mate in one; alpha-beta at depth 2 has a similar horizon). Track proven win/loss/draw values in the tree and report `mate_score − ply`.
5. Stockfish search time cap (a first attempt still hung on a silent fake engine and was discarded — see `PROGRESS.md`); no real Stockfish or Windows run yet.
6. Optional `engine-strength` subagent (read-only; runs `--no-promote` matches and reports W/D/L, standard error, ms/move, playouts/s) — matches now recur.
7. Analysis treats moving into a twofold repetition as a draw (both searches), so repeating once while winning can be labelled a Blunder. Consider threefold against the game history at the analysis root.
8. GUI polish: show "MCTS N" in the side panel's engine label; the analysis title truncates the playout count; cancel the draw-offer check when the human moves.
9. Remaining Phase 7 extras from the roadmap: opening-book ("Book") labels, Brilliant/Great/Miss labels, sounds and themes, tree reuse between moves in MCTS.
10. Minor cleanups: `best_prev_*.pt` backups are never pruned; stale `skipped` entries stay in the trained-games index after a game file is edited.
11. Repo housekeeping: the three games played on 2026-12-01 in `data/played_games/` are untracked. By design (Tech Stack note above, README) played games are committed so both machines can train on them, so they should be added before the next push if the user agrees.

## Decisions Log

_Claude Code: record significant implementation decisions here with a one-line reason._

- **Piece images:** Cburnett set from Wikimedia Commons (CC BY-SA 3.0 / GFDL / GPL), 250px PNGs in `gui/assets/` named `wP.png`…`bK.png` — standard open-licensed set; Wikimedia only serves fixed thumbnail widths.
- **Extra modules:** `engine/config.py` (config loading + local override), `engine/scoring.py` (cp ↔ win-prob ↔ value ↔ mate conversions), `gui/session.py` (pygame-free game logic so it can be unit-tested). Keeps GUI separate from logic.
- **Game end:** auto-ends on mate, stalemate, insufficient material, 75-move, fivefold, and when threefold repetition / 50-move rule *has actually occurred*; "Claim draw" covers claims one move ahead (python-chess's `claim_draw=True` would end games a move early).
- **Draw offers:** vs. engine, the engine accepts when its depth-1 eval is below `engine.draw_accept_below_cp`; in hot-seat mode the other player clicks Accept/Decline.
- **Value/cp scale:** network value v ∈ [-1,1] maps to win probability W = (v+1)/2, and to centipawns via the same logistic as analysis (k = 0.00368), so material, network and Stockfish scores are comparable.
- **Search:** iterative-deepening negamax alpha-beta; mates scored ±(mate_score − ply); depth-1 iteration always completes, deeper ones stop at the time limit; capture-only quiescence (no stand-pat in check) for the material evaluator; depth-1 children evaluated in one batch for the network.
- **Move encoding:** `from*64+to` (4096) for normal moves and queen promotions + 72 underpromotion slots (from-file × direction × N/B/R) = 4168 outputs, all in the side-to-move frame (Black mirrored with `square ^ 56`). 19 input planes (see `engine/encoding.py`).
- **Checkpoints:** store weights + architecture hparams + meta (`torch.load(weights_only=True)`), written atomically; optimizer state is not saved, so resuming restarts Adam.
- **Dataset cache:** binary planes bit-packed (145 bytes/position, ~17× smaller than float16, exact round trip) in `.npz` shards; cache key = path + size + mtime_ns + filter options + `ENCODING_VERSION`; `manifest.json` written last marks a complete cache.
- **Dataset loading:** IterableDataset yielding whole batches; shuffles shard order each epoch and positions within a shard; `num_workers: 0` default for Mac/Windows simplicity.
- **PGN filtering:** skip `*`/unknown results, non-standard variants, Chess960, games with parse errors or no moves; keep games with missing Elo when `min_elo` is set; only plain `.pgn` files.
- **Loss:** unmasked cross-entropy over all 4168 logits (target is always legal; masking happens at inference) + MSE value loss.
- **Training resume:** `train --data` continues from `models/latest.pt` unless `--fresh`; it never touches `best.pt` (promotion is done by `evaluate`).
- **Subagent added — `gui-checker`** (`.claude/agents/gui-checker.md`): read-only headless GUI driver for crashes, main-thread freezes and orientation, since GUI checks recur in Phases 1, 4 and 6.
- **Network inference:** batched `inference_mode` forward passes on the top-level device (MPS is ~7× faster than CPU at batch 30, though slower at batch 1, and leaf batches dominate); a model per (path, mtime, size, device) is shared between engines under a lock, superseded versions are evicted; an accelerator failure at runtime moves the net to CPU once.
- **Eval cache:** per-engine LRU keyed by (Zobrist hash, halfmove clock ≤ 100) — every input plane is covered; `need_priors=False` lets leaves and quiescence skip building prior dicts.
- **Network quiescence off** (`network_quiescence_depth: 0`): batch-1 stand-pat calls would cancel the batched-leaf speedup.
- **Fallback:** `engine.model: auto` → `best.pt`, else material (changed 2026-12-01: an unpromoted `latest.pt` is no longer used automatically, after the first trained net lost 0–20 to material; `latest` selects it explicitly); a missing/corrupt checkpoint falls back to material with a warning, and the GUI shows the active evaluator and a persistent short fallback note. Difficulty levels unchanged — the per-move time limit bounds the slower network.
- **GUI responsiveness:** engines (which may import torch and load a checkpoint), the engine's draw-offer evaluation and the eval-bar engine are all built/run in background threads; `resolve_model_path` lives in torch-free `engine/config.py` so the menu never imports torch.
- **Subagent added — `training-checker`** (`.claude/agents/training-checker.md`): read-only end-to-end check of dataset training, fine-tuning, the trained-games index and evaluation in a temp dir, since training verification recurs in Phases 3 and 5 and after any model/encoding change.
- **Trained-games index:** per machine (`data/cache/trained_index.json`, gitignored, since checkpoints aren't shared), keyed by sha256 of the PGN text with line endings normalised (robust to renames, git checkouts and autocrlf), written atomically; games are marked only after the checkpoint is saved.
- **Fine-tune base:** `latest.pt`, else `best.pt`; with neither, refuse unless `--fresh` (a fresh net trained on a few games would otherwise replace the material fallback). Own games skip Elo/count filters; unfinished (`*`) and 0-move games are not trained and stay unmarked. Writes `latest.pt`, never `best.pt`.
- **Matches (`training/self_play.py`):** each random opening (`evaluation.random_opening_plies`) is played twice with colors swapped (odd game counts round up); adjudicated draw at `evaluation.max_plies`; a missing `best.pt` means the material engine is the baseline; promotion requires score *above* the threshold and backs up the old best as `best_prev_<ts>.pt`; match games are never saved to `played_games/`.
- **GUI training:** "Train on my games" appears after a game ends and runs fine-tuning in a background thread that survives screen changes (cancelled only when the window closes, which saves nothing); promotion stays a deliberate `evaluate` step.
- **File replacement:** checkpoints and the index are written to a temp file and moved with `replace_with_retry` (retries `os.replace` on Windows `PermissionError` from antivirus/indexer locks).
- **Untrainable played games** (0 moves, unfinished, unreadable as PGN) are recorded in the index as `skipped` after one attempt so they aren't retried every run; because the key is a content hash, editing such a file makes it eligible again.
- **One trainer at a time:** dataset training and fine-tuning hold an `O_EXCL` lock file `models/.training.lock` (stolen only if > 6 h old), so the GUI and CLI can't overwrite each other's `latest.pt` or index updates.
- **Promotion uses a snapshot:** `evaluate` loads model A into memory before the match and promotes that snapshot, so a `latest.pt` rewritten by training mid-match can't be promoted untested; CLI `--a/--b` paths resolve relative to the current directory.
- **Subagent added — `analysis-checker`** (`.claude/agents/analysis-checker.md`): read-only check of move labels on known positions, mate handling, perspective, accuracy, cache and backend selection (Phase 6 and any later analysis/search change).
- **Analysis backends:** `own` searches the position *after* the played move at depth d−1 (exact score, comparable with the depth-d "before" search; root_scores are only alpha-beta bounds); `stockfish` uses `chess.engine` at fixed depth and memoises positions so the after-move analysis doubles as the next ply's before-move analysis. `auto` = Stockfish if `analysis.stockfish_path` is an executable file, else own (reason logged); an explicit `stockfish` that can't start is an error.
- **Reuse:** the before-move eval is reused as the after-move eval only when the played move *is* the engine's best (ΔW = 0 by definition); game-ending moves need no backend call (checkmate = MateGiven, stalemate/insufficient = 0).
- **Classification order:** engine's best move or a mating move → Best (overrides search noise); walking into a forced mate that wasn't there → Blunder; losing a forced mate → at least Mistake (`missed_mate`; a separate "Miss" label is left for Phase 7); otherwise ΔW thresholds from config. A slower mate is not penalised.
- **Accuracy:** Lichess per-move formula 103.1668·e^(−0.04354·100·ΔW) − 3.1669, clamped to 0–100 and rounded to 2 decimals; a player's accuracy is the plain mean over their moves.
- **Analysis cache:** `data/cache/analysis/<sha256>.json` keyed by start FEN + UCI moves + backend id (own: model path/mtime/size, depth, quiescence, time limit; Stockfish: version + depth); stores raw evals only, so labels are recomputed from current thresholds on load; cancelled/partial runs aren't cached.
- **Analysis GUI:** separate `gui/analysis_view.py`; the backend is built and run inside a background task (Stockfish start-up and torch stay off the main thread); "Analyze Game" on the game screen reviews the current game without saving it and Back returns to it; leaving cancels the analysis; closing the window waits briefly so Stockfish isn't orphaned.
- **Phase 7 search — MCTS (user's choice, 2026-12-01):** after the first network lost 0–20 under alpha-beta (good policy, noisy value), an AlphaZero/Leela-style PUCT search was added (`engine/mcts.py`): the policy chooses what to explore and many value evaluations are averaged. `search.algorithm: auto` = MCTS with a network, alpha-beta with the material evaluator (MCTS needs a policy; uniform priors would make it weak).
- **MCTS details:** c_puct 1.5; FPU = parent mean − 0.3·√(visited prior mass) (0 at a noised root); edge stats stored in the parent from the chooser's view; leaves gathered with virtual loss and evaluated 8 per forward pass (batch 1 = exact sequential MCTS); twofold repetition inside the tree = draw, never at the root; root shortcuts for mate in one (a low-prior mate might never be visited) and a single legal move; smart pruning stops when the runner-up can't catch up; final move = most visits, ties → Q → prior; no tree reuse in v1.
- **MCTS move order:** moves are sorted by side-relative squares (`ordered_moves`), because equal PUCT scores are broken by index and python-chess's own order differs between a position and its colour-mirror; this makes mirrored positions search identically.
- **MCTS budgets:** difficulty playouts 50 / 400 / 2000 (still capped by the time limit); `evaluate` uses 200 playouts and reports score ± standard error and ms/move; analysis uses 400 fixed playouts with no time limit, so results are deterministic and cacheable (cache id includes the MCTS parameters).
- **MCTS review fixes:** a draw offer vs. an MCTS engine is a quick 100-playout look (`DRAW_OFFER_PLAYOUTS`), not a full move search; MCTS analysis scores a claimable draw after a move as 0 (as `Engine.evaluate` does for alpha-beta) and memoises by FEN + moves since the last capture/pawn move (repetition history matters), never memoising a cancelled search; sampling temperature normalises visit counts first (no overflow) and below 1e-3 takes the most-visited move.
