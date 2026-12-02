# Chess Engine

A chess app with a learning neural network: play against the engine or a friend, train the
network on PGN datasets and on your own games, and review games move by move.

See `chess_engine_planning.md` for the design and roadmap.

## Setup on a fresh machine

Requires Python 3.10+ (developed on 3.13).

```bash
git clone <repo-url> Chess_Engine
cd Chess_Engine
python3 -m venv .venv
```

Activate the virtual environment:

- **macOS / Linux:** `source .venv/bin/activate`
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`

Then:

```bash
pip install -r requirements.txt
cp config.local.example.yaml config.local.yaml     # Windows: copy config.local.example.yaml config.local.yaml
pytest
```

Edit `config.local.yaml` for machine-specific settings (device override, Stockfish path).
It is gitignored and overrides keys in `config.yaml`.

## Usage

```bash
python main.py play                       # launch the GUI (start menu)
python main.py train --data data/datasets # train from PGN files in data/datasets/
python main.py train --played             # fine-tune on games played in the app
python main.py analyze path/to/game.pgn   # print an analysis report in the terminal
python main.py evaluate --a X --b Y       # model vs. model match (promotes A above 55%)
python main.py evaluate --algorithm-a mcts --playouts 200 --no-promote   # test MCTS vs. the baseline
python main.py watch                      # live training-loss chart (run in a 2nd terminal while training)
python main.py watch --save chart.png     # or save the latest run's chart as a PNG
python main.py viz-model                  # draw the network graph to logs/model_graph.png
```

- **Training charts:** training writes `logs/run_<time>_<kind>.csv` as it runs (every
  `training.metrics_every_batches` batches and at each epoch end). `watch` follows the newest run
  and switches when a new one starts; `--run <name>` shows an older one.
- **Model graph:** `viz-model` needs the Graphviz program as well as the pip packages:
  `brew install graphviz` on Mac; on Windows install it from graphviz.org and add its `bin`
  folder to PATH.

- **Search:** `search.algorithm` in `config.yaml` picks the search. `auto` uses MCTS (Leela-style,
  guided by the network's policy) when a trained network is loaded, and alpha-beta for the material
  engine. Difficulty sets the playouts (MCTS) or depth (alpha-beta) per move, both capped by a time limit.
- **Models:** `engine.model: auto` uses `models/best.pt` only. A newly trained `latest.pt` is used
  after it wins an `evaluate` match; until then the engine plays with the material evaluation.

- Put PGN datasets (e.g. monthly dumps from the Lichess open database, decompressed to `.pgn`)
  in `data/datasets/`. They are gitignored, and so are processed caches (`data/cache/`) and
  model checkpoints (`models/*.pt`).
- Games played in the app are saved to `data/played_games/`. These are small and are committed,
  so both machines can train on them.

## Credits

Piece images: "Cburnett" chess pieces by Colin M.L. Burnett, from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:SVG_chess_pieces),
licensed under CC BY-SA 3.0 / GFDL / GPL.
