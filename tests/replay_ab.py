"""Offline A/B replay for the init-match bonus.

Parses [replay] records written by tetris_automation.py's main loop into
bot.log, then re-decides each recorded move with the two INIT_BONUS_MODE
variants ("run" = current per-run scaling, "window" = old per-window count)
against the SAME observed board, piece and next-piece preview.

Use:  python tests/replay_ab.py [path_to_bot.log]
"""
import contextlib
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tetris_automation as t

RE_STEP = re.compile(
    r"step=(?P<step>\d+) piece=(?P<piece>\S+) pcells=(?P<pcells>\S+) "
    r"next=(?P<next>\S+) drop=(?P<drop>\S+) rot=(?P<rot>\d+) "
    r"slide=(?P<slide>[+-]?\d+) placed=(?P<placed>\S+)")

SAMPLE_LINES = [
    "[replay] init 9,0,bb7400/6,7,399bff",
    "[replay] step=0 piece=bb7400,399bff pcells=(0,2)(0,3) next=f03c78,c8c83c drop=2-3 rot=1 slide=+1 placed=(8,2)(9,2)",
    "[replay] grid 341c22,341c22,bb7400,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22/"
    "341c22,341c22,341c22,341c22,341c22,341c22,341c22,341c22",
]


def parse_color(s):
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def parse_cells(s):
    return [(int(a), int(b)) for a, b in re.findall(r"\((\d+),(\d+)\)", s)]


def parse_grid(line):
    rows = line.strip().split("grid ", 1)[1].split("/")
    return [[parse_color(x) for x in row.split(",")] for row in rows]


def parse_init(line):
    cells = []
    for item in line.strip().split("init ", 1)[1].split("/"):
        r, c, h = item.split(",")
        cells.append({"row": int(r), "col": int(c), "color": parse_color(h)})
    return cells


def parse_next(s):
    if s == "None":
        return None
    return [parse_color(x) for x in s.split(",")]


def init_bonus_term(test, mode):
    """The init-match bonus score_placement would pay for this final board."""
    if mode == "window":
        b = 0
        for r in range(t.GRID_ROWS):
            for c in range(t.GRID_COLS - 3):
                win = test[r][c:c + 4]
                if (all(t.is_occupied(x) for x in win)
                        and all(t.color_similar(win[0], x) for x in win[1:])
                        and any((r, cc) in t.initial_set for cc in range(c, c + 4))):
                    b += t.INIT_MATCH_BONUS
        for c in range(t.GRID_COLS):
            for r in range(t.GRID_ROWS - 3):
                win = [test[rr][c] for rr in range(r, r + 4)]
                if (all(t.is_occupied(x) for x in win)
                        and all(t.color_similar(win[0], x) for x in win[1:])
                        and any((rr, c) in t.initial_set for rr in range(r, r + 4))):
                    b += t.INIT_MATCH_BONUS
        return b
    return sum(max(0, len(run) - 3) * t.INIT_MATCH_BONUS
               for run in t.match_runs(test) if any(cell in t.initial_set for cell in run))


def decide(grid, piece, next_colors, mode):
    t.INIT_BONUS_MODE = mode
    with contextlib.redirect_stdout(io.StringIO()):
        return t.find_best_placement(grid, piece, next_colors)


def move_key(p):
    if p["placed"] is None:
        return None
    return (tuple(sorted(p["placed"])), p["rotations"], p["slide"])


def rot_colors(cells, colors):
    """Same rotation -> color mapping find_best_placement uses."""
    rc = [list(colors)]
    cur_c, cur_col = list(cells), list(colors)
    for _ in range(3):
        cur_c, cur_col = t.rotate_piece(cur_c, cur_col)
        if sorted(cur_c) == sorted(cells):
            break
        rc.append(list(cur_col))
    return rc


def final_board(grid, p, piece):
    test = [row[:] for row in grid]
    if p["placed"] is None:
        return test
    rc = rot_colors(piece["cells"], piece["colors"])
    for (r, c), col in zip(p["placed"], rc[p["rotations"]]):
        test[r][c] = col
    return test


def parse_log(path):
    init_cells = []
    steps = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("[replay] init"):
            init_cells = parse_init(line)
        elif line.startswith("[replay] step"):
            m = RE_STEP.search(line)
            if not m:
                continue
            grid = None
            steps.append((init_cells, m, grid))
        elif line.startswith("[replay] grid") and steps and steps[-1][2] is None:
            steps[-1] = (steps[-1][0], steps[-1][1], parse_grid(line))
    return [s for s in steps if s[2] is not None]


def selftest():
    for ln in SAMPLE_LINES:
        if ln.startswith("[replay] init"):
            ic = parse_init(ln)
            assert ic == [{"row": 9, "col": 0, "color": (187, 116, 0)},
                          {"row": 6, "col": 7, "color": (57, 155, 255)}], ic
        elif ln.startswith("[replay] step"):
            m = RE_STEP.search(ln)
            assert m.group(1) == "0" and m.group("next") == "f03c78,c8c83c"
            assert parse_cells(m.group("pcells")) == [(0, 2), (0, 3)]
            assert parse_next(m.group("next")) == [(240, 60, 120), (200, 200, 60)]
        else:
            g = parse_grid(ln)
            assert len(g) == 10 and len(g[0]) == 8, (len(g), len(g[0]))
            assert g[0][2] == (187, 116, 0), g[0][2]
    print("selftest OK")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(t.SCRIPT_DIR, "bot.log")
    steps = parse_log(path)
    if not steps:
        print(f"no [replay] records found in {path} (run the bot at least one level first)")
        return
    print(f"{len(steps)} recorded moves in {path}")

    total_run = 0.0
    total_win = 0.0
    disagree = 0
    for idx, (init_cells, m, grid) in enumerate(steps):
        t.initial_cells = list(init_cells)
        t.initial_set = {(ic["row"], ic["col"]) for ic in init_cells}
        piece = {"cells": parse_cells(m.group("pcells")),
                 "colors": [parse_color(x) for x in m.group("piece").split(",")]}
        next_colors = parse_next(m.group("next"))

        p_run = decide(grid, piece, next_colors, "run")
        p_win = decide(grid, piece, next_colors, "window")
        k_run = move_key(p_run)
        k_win = move_key(p_win)
        if k_run != k_win:
            disagree += 1
            b_run = init_bonus_term(final_board(grid, p_run, piece), "run") if p_run["placed"] else 0.0
            b_win = init_bonus_term(final_board(grid, p_win, piece), "window") if p_win["placed"] else 0.0
            print(f"  step {m.group(1)}: run  -> {move_str(p_run)} init={b_run:.0f}"
                  f"  | window -> {move_str(p_win)} init={b_win:.0f}")
        total_run += init_bonus_term_board(p_run, grid, piece, "run")
        total_win += init_bonus_term_board(p_win, grid, piece, "window")

    print(f"\ndisagreements: {disagree}/{len(steps)}")
    print(f"total init-match bonus paid: run={total_run:.0f}  window={total_win:.0f}")


def move_str(p):
    if p["placed"] is None:
        return "none"
    cols = sorted(c for _, c in p["placed"])
    cs = f"{cols[0]}" if len(set(cols)) == 1 else f"{min(cols)}-{max(cols)}"
    return f"col {cs} rot {p['rotations']} slide {p['slide']:+d} {p['placed']}"


def init_bonus_term_board(p, grid, piece, mode):
    return init_bonus_term(final_board(grid, p, piece), mode) if p["placed"] else 0.0


if __name__ == "__main__":
    main()
