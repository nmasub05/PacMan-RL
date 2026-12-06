"""Small Pac-Man game with Q-learning ghosts. Run with: python game.py"""

import asyncio
import json
import random
import sys
from pathlib import Path

ROWS = (
    "###########",
    "#.........#",
    "#.##.#.##.#",
    "#....D....#",
    "#.##GGG##.#",
    "#.#######.#",
    "#.........#",
    "#.##...##.#",
    "###########",
)
START_POSITION = (5, 6)
GHOST_START = (5, 4)  # same tile the ghosts were trained from
TILE_SIZE = 40
PELLET_SCORE = 10
PLAYER_DELAY = 280  # ms between player steps while a key is held (half speed)
GHOST_DELAY = 400  # ms between ghost steps (half speed)
MODEL_DIR = Path(__file__).resolve().parent / "models"

MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
HEADINGS = {(0, 0): 0, (0, -1): 1, (1, 0): 2, (0, 1): 3, (-1, 0): 4}

# name: (color, release time in ms after the round starts, waiting tile in the pen)
GHOSTS = {
    "red": ((255, 60, 60), 0, (5, 4)),
    "pink": ((255, 150, 200), 3000, (4, 4)),
    "blue": ((60, 200, 255), 6000, (6, 4)),
    "orange": ((255, 165, 40), 9000, (5, 4)),
}


# ---------- map and movement (train_simple.py imports these) ----------

def tile_at(position):
    x, y = position
    if 0 <= y < len(ROWS) and 0 <= x < len(ROWS[0]):
        return ROWS[y][x]
    return "#"


def is_floor(position):
    return tile_at(position) == "."


def move(position, direction, ghost=False):
    """Try one step. Ghosts may enter the pen and door; Pac-Man may not."""
    new = (position[0] + direction[0], position[1] + direction[1])
    tile = tile_at(new)
    allowed = tile != "#" if ghost else tile == "."
    return new if allowed else position


class GameState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.player = START_POSITION
        self.pellets = {
            (x, y)
            for y, row in enumerate(ROWS)
            for x, tile in enumerate(row)
            if tile == "." and (x, y) != START_POSITION
        }
        self.score = 0

    @property
    def won(self):
        return not self.pellets

    def move_player(self, direction):
        if self.won:
            return
        self.player = move(self.player, direction)
        if self.player in self.pellets:
            self.pellets.remove(self.player)
            self.score += PELLET_SCORE


# ---------- ghost brains ----------

def load_q_table(name):
    """Read models/<name>_q_table.json into {state tuple: [up, down, left, right]}."""
    path = MODEL_DIR / f"{name}_q_table.json"
    if not path.exists():
        print(f"Warning: {path} not found, {name} will move randomly")
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {tuple(map(int, key.split(","))): row for key, row in data["q"].items()}


def choose_move(table, ghost_pos, game, heading, rng=random):
    """Pick the highest-valued legal move for the current state."""
    legal = [a for a, d in MOVES.items() if move(ghost_pos, d, ghost=True) != ghost_pos]
    state = (*ghost_pos, *game.player, HEADINGS[heading])
    row = table.get(state)
    if row is None:  # state never seen in training: wander randomly
        return rng.choice(legal)
    scores = dict(zip(MOVES, row))
    best = max(scores[a] for a in legal)
    return rng.choice([a for a in legal if scores[a] == best])


def make_ghosts():
    return [
        {"name": name, "color": color, "release": release, "pos": pen,
         "released": False, "next_move": 0}
        for name, (color, release, pen) in GHOSTS.items()
    ]


# ---------- the game ----------

async def run_game():
    import pygame

    if sys.platform == "emscripten":
        pygame.display.init()
    else:
        pygame.init()
    screen = pygame.display.set_mode((len(ROWS[0]) * TILE_SIZE, len(ROWS) * TILE_SIZE))
    clock = pygame.time.Clock()
    keys = {
        pygame.K_UP: (0, -1),
        pygame.K_DOWN: (0, 1),
        pygame.K_LEFT: (-1, 0),
        pygame.K_RIGHT: (1, 0),
    }
    tables = {name: load_q_table(name) for name in GHOSTS}

    game = GameState()
    ghosts = make_ghosts()
    heading = (0, 0)  # last direction Pac-Man moved; part of the ghosts' state
    held = None
    next_player_move = 0
    round_start = pygame.time.get_ticks()
    game_over = False
    running = True

    def caught():
        return any(g["released"] and g["pos"] == game.player for g in ghosts)

    while running:
        now = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game, ghosts = GameState(), make_ghosts()
                    heading, held, game_over = (0, 0), None, False
                    round_start = now
                elif event.key in keys and not (game_over or game.won):
                    held = heading = keys[event.key]
                    game.move_player(held)
                    game_over = caught()
                    next_player_move = now + PLAYER_DELAY

        if not (game_over or game.won):
            # Pac-Man keeps moving while a key is held
            if held and now >= next_player_move:
                game.move_player(held)
                game_over = caught()
                next_player_move = now + PLAYER_DELAY

            # Ghosts: release on schedule, then step on their own timer
            for g in ghosts:
                if not g["released"] and now - round_start >= g["release"]:
                    g["released"] = True
                    g["pos"] = GHOST_START
                    g["next_move"] = now + GHOST_DELAY
                if g["released"] and now >= g["next_move"]:
                    action = choose_move(tables[g["name"]], g["pos"], game, heading)
                    g["pos"] = move(g["pos"], MOVES[action], ghost=True)
                    g["next_move"] = now + GHOST_DELAY
            game_over = game_over or caught()

        if game_over:
            pygame.display.set_caption(f"Game over! Score: {game.score} - Press R to restart")
        elif game.won:
            pygame.display.set_caption(f"You win! Score: {game.score} - Press R to restart")
        else:
            pygame.display.set_caption(
                f"Pac-Man - Score: {game.score} - Pellets: {len(game.pellets)}"
            )

        # drawing
        screen.fill((15, 15, 28))
        for y, row in enumerate(ROWS):
            for x, tile in enumerate(row):
                rect = (x * TILE_SIZE, y * TILE_SIZE, TILE_SIZE, TILE_SIZE)
                if tile == "#":
                    pygame.draw.rect(screen, (32, 70, 190), rect)
                elif tile == "G":
                    pygame.draw.rect(screen, (45, 45, 58), rect)
                elif tile == "D":
                    pygame.draw.rect(screen, (235, 105, 170), rect)
                elif (x, y) in game.pellets:
                    center = (x * TILE_SIZE + 20, y * TILE_SIZE + 20)
                    pygame.draw.circle(screen, (245, 225, 190), center, 4)

        for g in ghosts:
            center = (g["pos"][0] * TILE_SIZE + 20, g["pos"][1] * TILE_SIZE + 20)
            pygame.draw.circle(screen, g["color"], center, 15)
        player_center = (game.player[0] * TILE_SIZE + 20, game.player[1] * TILE_SIZE + 20)
        pygame.draw.circle(screen, (255, 220, 40), player_center, 15)

        pygame.display.flip()
        clock.tick(60)
        await asyncio.sleep(0)

    pygame.quit()


if __name__ == "__main__":
    asyncio.run(run_game())
