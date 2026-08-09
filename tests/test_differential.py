import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tetris_automation as t

# Differential tests against independent naive references, on random boards.
# Run from the project root:  python tests/test_differential.py

EMPTY = t.EMPTY_COLOR
BG = t.BG_COLOR
COLORS = [(187, 116, 0), (57, 155, 255), (30, 180, 90), (240, 60, 120),
          (200, 200, 60), (150, 90, 220), (255, 140, 30), (70, 220, 220)]

random.seed(42)


def board(n=0.5, colors=3):
    g = [[EMPTY] * t.GRID_COLS for _ in range(t.GRID_ROWS)]
    for r in range(t.GRID_ROWS):
        for c in range(t.GRID_COLS):
            x = random.random()
            if x < n:
                g[r][c] = random.choice(COLORS[:colors])
            elif x < n + 0.12:
                g[r][c] = BG
    return g


def ref_runs(grid):
    """Naive maximal-run scan, written straight from the definition."""
    runs = []
    for r in range(t.GRID_ROWS):
        c = 0
        while c < t.GRID_COLS:
            base = grid[r][c]
            if not t.is_occupied(base):
                c += 1
                continue
            end = c + 1
            while end < t.GRID_COLS and t.is_occupied(grid[r][end]) and t.color_similar(grid[r][end], base):
                end += 1
            if end - c >= 4:
                runs.append([(r, cc) for cc in range(c, end)])
            c = end
    for c in range(t.GRID_COLS):
        r = 0
        while r < t.GRID_ROWS:
            base = grid[r][c]
            if not t.is_occupied(base):
                r += 1
                continue
            end = r + 1
            while end < t.GRID_ROWS and t.is_occupied(grid[end][c]) and t.color_similar(grid[end][c], base):
                end += 1
            if end - r >= 4:
                runs.append([(rr, c) for rr in range(r, end)])
            r = end
    return runs


for i in range(300):
    g = board(random.choice([0.25, 0.5, 0.75]), random.choice([2, 3, 5, 7]))
    a = sorted(t.match_runs(g))
    b = sorted(ref_runs(g))
    assert a == b, (i, a, b)
print("differential match_runs: 300 random boards OK")


def ref_drop(grid, cells):
    cells = list(dict.fromkeys(cells))
    for r, c in cells:
        if not (0 <= r < t.GRID_ROWS and 0 <= c < t.GRID_COLS):
            return None
        if t.is_occupied(grid[r][c]):
            return None
    while True:
        nxt = [(r + 1, c) for r, c in cells]
        for r, c in nxt:
            if r >= t.GRID_ROWS:
                return sorted(cells)
            if t.is_occupied(grid[r][c]):
                return sorted(cells)
        cells = nxt


for i in range(300):
    g = board(random.choice([0.25, 0.5, 0.75]), random.choice([2, 4, 6]))
    cells = random.choice([[(0, 0), (0, 1)], [(0, 0), (1, 0)], [(2, 3)],
                           [(0, 7), (0, 6)], [(5, 4), (6, 4)]])
    a = t.simulate_drop(g, cells)
    b = ref_drop(g, cells)
    assert sorted(a) == sorted(b) if a and b else a == b, (i, g, cells, a, b)
print("differential simulate_drop: 300 random boards OK")

t.initial_set = set()
for i in range(300):
    g = board(random.choice([0.3, 0.6, 0.85]), random.choice([2, 4, 6]))
    h = t.column_heights(g)
    ref_h = []
    for c in range(t.GRID_COLS):
        hi = 0
        for r in range(t.GRID_ROWS):
            if t.is_occupied(g[r][c]):
                hi = t.GRID_ROWS - r
                break
        ref_h.append(hi)
    assert h == ref_h, (i, h, ref_h)
print("differential column_heights: 300 random boards OK")

print("ALL DIFFERENTIAL TESTS PASSED")
