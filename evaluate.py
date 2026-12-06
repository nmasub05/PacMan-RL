import random
import sys
from math import gcd

from game import (
    GHOST_DELAY, GHOST_START, GHOSTS, MOVES, PLAYER_DELAY,
    GameState, choose_move, load_q_table, move,
)
from train import MAX_STEPS, RANDOM_PACMAN, pacman_move

TIME_LIMIT = MAX_STEPS * PLAYER_DELAY
TICK = gcd(PLAYER_DELAY, GHOST_DELAY)


def captured_by(positions, game):
    for name, pos in positions.items():
        if pos == game.player:
            return name
    return None


def play_game(tables, pacman_rng, ghost_rng):
    game, heading = GameState(), (0, 0)
    positions = {}  # only ghosts that have been released

    for time in range(0, TIME_LIMIT, TICK):
        #release ghosts on schedule
        for name, (_, release, _) in GHOSTS.items():
            if time == release:
                positions[name] = GHOST_START

        #Pac-Man moves 20% random,
        if time % PLAYER_DELAY == 0:
            if pacman_rng.random() < RANDOM_PACMAN:
                options = [d for d in MOVES.values() if move(game.player, d) != game.player]
                heading = pacman_rng.choice(options)
            else:
                heading = pacman_move(game)
            game.move_player(heading)
            captor = captured_by(positions, game)
            if captor:
                return "capture", captor, time
            if game.won:
                return "win", None, time

        #ghosts moce on their own timers
        for name, (_, release, _) in GHOSTS.items():
            if name not in positions or time == release or (time - release) % GHOST_DELAY != 0:
                continue
            action = choose_move(tables[name], positions[name], game, heading, rng=ghost_rng)
            positions[name] = move(positions[name], MOVES[action], ghost=True)
            captor = captured_by(positions, game)
            if captor:
                return "capture", captor, time

    return "timeout", None, TIME_LIMIT


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7

    tables = {name: load_q_table(name) for name in GHOSTS}
    captures = dict.fromkeys(GHOSTS, 0)
    capture_ms = dict.fromkeys(GHOSTS, 0)
    wins = timeouts = 0
    pacman_seeds, ghost_seeds = random.Random(seed), random.Random(seed + 1)

    for _ in range(games):
        pacman_rng = random.Random(pacman_seeds.getrandbits(64))
        ghost_rng = random.Random(ghost_seeds.getrandbits(64))
        outcome, captor, time = play_game(tables, pacman_rng, ghost_rng)
        if outcome == "capture":
            captures[captor] += 1
            capture_ms[captor] += time
        elif outcome == "win":
            wins += 1
        else:
            timeouts += 1

    print(f"{games} games, seed {seed}, time limit {TIME_LIMIT / 1000:g}s")
    print(f"Pac-Man wins: {wins}, timeouts: {timeouts}")
    print("Ghost    Captures (rate)   Avg time (s)")
    for name in GHOSTS:
        rate = captures[name] / games
        avg_time = f"{capture_ms[name] / captures[name] / 1000:.2f}" if captures[name] else "n/a"
        print(f"{name:<8} {captures[name]:>4} ({rate:>6.1%})   {avg_time:>12}")


if __name__ == "__main__":
    main()
