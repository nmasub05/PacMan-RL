# Pac-Man RL Project

Small Pac-Man game and tabular Q-learning project. Python and Pygame are the
only external requirements; training uses Python's standard library.

## Run the game (macOS)

From Terminal, go to the project folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python game.py
```

Use the arrow keys to move. Pac-Man keeps moving in the last direction until a
different arrow key is pressed. Collect all pellets; each is worth 10 points.
Press **R** to restart or **Esc** to quit.

At launch, the game loads any policies it finds in `models/`. The ghosts appear
in the pen and leave at staggered times: Red immediately, then Pink, Blue, and
Orange at three-second intervals. If a policy file is missing, that ghost moves
randomly instead.

## Train ghosts

The current trainer takes a ghost name as a positional argument and uses the
fixed `EPISODES = 10000` setting in `train.py`. With the virtual environment
active, train one ghost:

```bash
python train.py red
```

Or train all four individually, one after another:

```bash
python train.py all
```

Valid names are `red`, `pink`, `blue`, `orange`, and `all`. Each trained table
is written to `models/<name>_q_table.json`. The trainer prints progress every
500 episodes, but does not yet report capture rate or other evaluation metrics.

For a short pilot, temporarily change `EPISODES = 10000` near the top of
`train.py` to `EPISODES = 250`, run `python train.py red`, then restore it to
4000 before the full comparison. Training overwrites the model file for that
ghost, so copy or rename a policy first if you want to keep multiple versions.

## Evaluate saved ghosts

Run the headless evaluation  with Python's standard library:

```bash
python3 evaluate.py
```

A round ends at the first capture, pellet clear, or timeout. Only the first
ghost to catch Pac-Man earns a capture. At the same timestamp, Pac-Man moves
before the ghosts, which move in release order. If Pac-Man steps onto a tile
shared by several ghosts, the earliest released ghost gets credit.

## Current state and next work

- `game.py` has the 11×9 maze, keyboard-controlled Pac-Man, pellets, and score.
- `train.py` has the headless environment, shared Q-learning update, and four
  reward functions. They are in `make_reward()`; Red chases, Pink aims ahead,
  Blue favors nearby junctions, and Orange favors distance and survival.
- The trainer runs ghosts separately against the same pellet-seeking Pac-Man
  policy. It saves Q-table JSON files under `models/`, which `game.py` loads.
- The game moves the ghosts, applies staggered release, and ends the round when
  a ghost catches Pac-Man. Unseen states use random legal ghost moves.

