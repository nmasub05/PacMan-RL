import json
import random
import sys
from collections import deque
from pathlib import Path

from game import GameState, ROWS, is_floor, move

MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
GHOSTS = ["red", "pink", "blue", "orange"]
HEADINGS = {(0, 0): 0, (0, -1): 1, (1, 0): 2, (0, 1): 3, (-1, 0): 4}
START = (5, 4)
MAX_STEPS = 150
EPISODES = 10000
ALPHA, GAMMA = 0.15, 0.95
EPS_MIN, EPS_DECAY = 0.05, 0.9995
RANDOM_PACMAN = 0.2

# Junction = a floor tile with 3+ open neighbors (used by blue)
JUNCTIONS = {
    (x, y)
    for y, row in enumerate(ROWS)
    for x, tile in enumerate(row)
    if tile == "." and sum(is_floor((x + dx, y + dy)) for dx, dy in MOVES.values()) >= 3
}


def legal_actions(pos):
    return [a for a, d in MOVES.items() if move(pos, d, ghost=True) != pos]


def distance(start, goal):
    """Shortest path length for a ghost (breadth-first search), or None."""
    if start == goal:
        return 0
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        pos, steps = queue.popleft()
        for d in MOVES.values():
            nxt = move(pos, d, ghost=True)
            if nxt in seen:
                continue
            if nxt == goal:
                return steps + 1
            seen.add(nxt)
            queue.append((nxt, steps + 1))
    return None


def pacman_move(game):
    """Step toward the nearest pellet along a shortest path."""
    start = game.player
    queue, first = deque([start]), {start: None}
    while queue:
        pos = queue.popleft()
        if pos in game.pellets:
            return first[pos] or (0, 0)
        for d in MOVES.values():
            nxt = move(pos, d)
            if nxt == pos or nxt in first:
                continue
            first[nxt] = d if pos == start else first[pos]
            queue.append(nxt)
    return (0, 0)


def pink_target(pac, heading):
    """Up to 2 tiles ahead of Pac-Man."""
    target = pac
    for x in range(2):
        ahead = (target[0] + heading[0], target[1] + heading[1])
        if not is_floor(ahead):
            break
        target = ahead
    return target


def progress(before, after):
    return 0 if before is None or after is None else before - after


def reward(name, old_ghost, old_pac, ghost, pac, heading, event):
    if event == "capture":
        return 10.0
    if event == "pacman_win":
        return -10.0
    if event == "timeout":
        return 2.0 if name == "orange" else -2.0

    new_dist = distance(ghost, pac)
    if name == "red":  # chase directly
        return 0.2 * progress(distance(old_ghost, old_pac), new_dist) - 0.02
    if name == "pink":  # ambush: head for the tile ahead of Pac-Man
        target = pink_target(pac, heading)
        arrived = 1.0 if ghost == target and old_ghost != target else 0.0
        return 0.2 * progress(distance(old_ghost, target), distance(ghost, target)) + arrived - 0.02
    if name == "blue":  # patrol junctions near Pac-Man
        near = new_dist is not None and new_dist <= 4
        entered = ghost in JUNCTIONS and ghost != old_ghost
        return (0.75 if entered and near else 0.0) + (0.1 if ghost in JUNCTIONS and near else 0.0) - 0.02
    # orange: stay at medium distance
    if new_dist is None:
        return -0.02
    if new_dist <= 2:
        return -0.22
    return 0.08 if new_dist >= 4 else -0.02


def train(name, seed=7):
    rng = random.Random(seed)
    q = {}  # state -> {action: value}

    def values(state):
        return q.setdefault(state, {a: 0.0 for a in MOVES})

    for episode in range(EPISODES):
        epsilon = max(EPS_MIN, EPS_DECAY ** episode)
        game, ghost, heading, steps, event = GameState(), START, (0, 0), 0, None

        while event is None:
            pac = game.player
            state = (*ghost, *pac, HEADINGS[heading])
            options = legal_actions(ghost)

            # choose: explore randomly, otherwise take the best-known action
            if rng.random() < epsilon:
                action = rng.choice(options)
            else:
                v = values(state)
                best = max(v[a] for a in options)
                action = rng.choice([a for a in options if v[a] == best])

            # ghost moves, then Pac-Man moves
            old_ghost, old_pac = ghost, pac
            ghost = move(ghost, MOVES[action], ghost=True)
            steps += 1
            if ghost == game.player:
                event = "capture"
            else:
                if rng.random() < RANDOM_PACMAN:
                    open_moves = [d for d in MOVES.values() if move(game.player, d) != game.player]
                    heading = rng.choice(open_moves)
                else:
                    heading = pacman_move(game)
                game.move_player(heading)
                if ghost == game.player:
                    event = "capture"
                elif game.won:
                    event = "pacman_win"
            if event is None and steps >= MAX_STEPS:
                event = "timeout"

            r = reward(name, old_ghost, old_pac, ghost, game.player, heading, event)

            # Q-learning update
            next_state = (*ghost, *game.player, HEADINGS[heading])
            future = 0.0 if event else max(values(next_state)[a] for a in legal_actions(ghost))
            old = values(state)[action]
            values(state)[action] = old + ALPHA * (r + GAMMA * future - old)

        if (episode + 1) % 500 == 0:
            print(f"{name}: episode {episode + 1}/{EPISODES}, states {len(q)}")

    path = Path("models") / f"{name}_q_table.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {"ghost": name, "episodes": EPISODES, "seed": seed},
        "actions": list(MOVES),
        "alpha": ALPHA,
        "gamma": GAMMA,
        "q": {",".join(map(str, s)): [v[a] for a in MOVES] for s, v in sorted(q.items())},
    }, indent=2) + "\n")
    print(f"Saved: {path}")


if __name__ == "__main__":
    choice = sys.argv[1] if len(sys.argv) > 1 else "all"
    for ghost_name in GHOSTS if choice == "all" else [choice]:
        train(ghost_name)