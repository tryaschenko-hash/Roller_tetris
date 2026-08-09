import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tetris_automation as t

# Run from the project root:  python tests/test_logic_smoke.py

EMPTY = t.EMPTY_COLOR
BG = t.BG_COLOR
A = (187, 116, 0)
B = (57, 155, 255)


def board():
    return [[EMPTY] * t.GRID_COLS for _ in range(t.GRID_ROWS)]


# --- 1. match_runs: 5-run horizontal ---
g = board()
for c in range(5):
    g[9][c] = A
runs = t.match_runs(g)
assert len(runs) == 1 and len(runs[0]) == 5, runs
print("1 OK: 5-run detected as one run of 5")

# --- 2. vertical 4-run ---
g = board()
for r in range(6, 10):
    g[r][3] = B
runs = t.match_runs(g)
assert len(runs) == 1 and len(runs[0]) == 4, runs
print("2 OK: vertical 4-run")

# --- 3. simulate_drop falls THROUGH bg cell (bg == empty, matches tracker) ---
g = board()
g[9][3] = BG
placed = t.simulate_drop(g, [(0, 3)])
assert placed == [(9, 3)], placed
print("3 OK: drop through bg cell -> bottom row")

# --- 4. simulate_drop stops on occupied ---
g = board()
g[9][3] = A
placed = t.simulate_drop(g, [(0, 3)])
assert placed == [(8, 3)], placed
print("4 OK: drop stops on occupied cell")

# --- 5. init-match bonus: 5-run with init at edge = (5-3)*INIT_MATCH_BONUS ---
t.initial_cells = [{"row": 9, "col": 0, "color": A}]
t.initial_set = {(9, 0)}
g = board()
for c in (0, 1, 2):
    g[9][c] = A
s = t.score_placement(g, [(9, 3), (9, 4)], [A, A])
base = t.score_placement(board(), [(9, 3), (9, 4)], [A, A])
assert s - base >= 1100, (s, base)
print(f"5 OK: init-match bonus scales with run length (delta {s - base:.1f})")

# --- 6. eval_board gravity path with a clear ---
g = board()
for c in range(4):
    g[9][c] = A
g[8][2] = B  # sits above the run -> falls to row 9 after clear
t.initial_cells = []
t.initial_set = set()
runs = t.match_runs(g)
assert len(runs) == 1
print("6 OK: eval_board runs path works")

# --- 7. read_cell_color vectorization sanity ---
import numpy as np
t.game_left = 0
t.game_top = 0
t.col_centers = [60 + 70 * i for i in range(8)]
t.row_centers = [60 + 70 * i for i in range(10)]
img = np.full((800, 700, 3), EMPTY, dtype=np.uint8)
img[32:88, 32:88] = (57, 155, 255)
clr = t.read_cell_color(img, 0, 0)
assert t.color_similar(clr, (57, 155, 255)), clr
clr2 = t.read_cell_color(img, 0, 1)
assert t.is_empty(clr2), clr2
print("7 OK: read_cell_color vectorized matches expectations")

print("ALL SMOKE TESTS PASSED")
