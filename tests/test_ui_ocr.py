import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ui_ocr as u

# Run from the project root:  python tests/test_ui_ocr.py
# The Blocks/ frames (ignored by git) are used where present; the synthetic
# tests always run.

BLOCKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Blocks")


FONT = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def make_glyph(digit):
    rows = FONT[digit]
    g = np.zeros((len(rows), len(rows[0])), dtype=bool)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == "1":
                g[r, c] = True
    return g


def synth_timer_frame(mmss):
    """A synthetic full-width grayscale frame with the timer glyphs at the
    real cell positions."""
    gray = np.full((282, 792), 40, dtype=np.int32)
    for i, ch in enumerate(list(mmss)):
        if ch == ":":
            g = np.zeros((10, 3), dtype=bool)
            g[1:4, :] = True
            g[7:10, :] = True
        else:
            g = make_glyph(ch)
        cx = u.TIMER_CELL_X[i]
        x0 = cx - g.shape[1] // 2
        gray[271:271 + g.shape[0], x0:x0 + g.shape[1]] += g.astype(int) * 150
    return gray.astype(np.uint8)


# --- 1. extract_glyphs splits digits and merges the colon dots ---
gray = synth_timer_frame("00:59")
glyphs = u.extract_glyphs(gray, *u.TIMER_CROP)
assert len(glyphs) == 5, len(glyphs)
print("1 OK: timer '00:59' splits into 5 glyphs (colon dots merged)")

# --- 2. GlyphStore matching ---
store = u.GlyphStore()
store.add("1", make_glyph("1"))
store.add("7", make_glyph("7"))
assert store.match(make_glyph("1")) == "1"
assert store.match(make_glyph("7")) == "7"
assert store.match(make_glyph("3")) is None
print("2 OK: template matching")

# --- 3. synthetic timer OCR end-to-end ---
store2 = u.GlyphStore()
for ch in "059":
    store2.add(ch, make_glyph(ch))
# build the ':' template the way extraction merges the colon dots
crop = u.extract_glyphs(synth_timer_frame("00:59"), *u.TIMER_CROP)
colon = [g["patch"] for g in crop if g["w"] <= 4][0]
store2.add(":", colon)
mmss = u.ocr_timer(synth_timer_frame("00:50"), store2)
assert mmss == "00:50", mmss
assert u.timer_to_seconds(mmss) == 50
print("3 OK: timer OCR + timer_to_seconds")

# --- 4. real calibration frame: score '0' + timer '00:59' ---
seed = os.path.join(BLOCKS, "scores.png")
frame0 = os.path.join(BLOCKS, "frame_move_000.png")
if os.path.exists(seed) and os.path.exists(frame0):
    img0 = np.zeros((283, 793, 3), dtype=np.uint8)
    g0 = u._to_gray(np.ascontiguousarray(img0))
    # seed store exactly like ui_ocr.init() would
    store3 = u.GlyphStore()
    tmp = u.SEED_PATH
    u.SEED_PATH = seed
    img = __import__("cv2").imread(seed)
    gray = u._to_gray(img)
    for g in u.extract_glyphs(gray, *u.TIMER_CROP):
        cx = g["x"] + g["w"] // 2
        d, dist = min(((i, abs(u.TIMER_CELL_X[i] - cx)) for i in range(5)), key=lambda t: t[1])
        if dist <= 7:
            store3.add({0: "0", 1: "0", 2: ":", 3: "5", 4: "9"}[d], g["patch"])
    for g in u.extract_glyphs(gray, *u.SCORE_CROP):
        store3.add("0", g["patch"])
    u.SEED_PATH = tmp

    frame = __import__("cv2").imread(frame0)
    assert u.ocr_score(frame, store3) == "0", u.ocr_score(frame, store3)
    # The Blocks/ frames are overwritten by every live run (gitignored), so
    # only the seed check above is strict. The timer must read as a valid
    # mm:ss countdown value in the plausible level range.
    store_full = u.GlyphStore()
    store_full.load()
    t = u.ocr_timer(frame, store_full)
    secs = u.timer_to_seconds(t)
    assert t is not None and secs is not None and 40 <= secs <= 61, t
    print("4 OK: frame_move_000 -> score=0 timer=%s" % t)
else:
    print("4 SKIP: Blocks/scores.png or frame_move_000.png not present")

# --- 5. auto-learning solver recovers every digit from the countdown ---
store4 = u.GlyphStore(path=os.path.join(tempfile.gettempdir(), "ui_templates_solver_test.json"))
learner = u.TimerLearner(store4)
t0 = 1000.0
learner.start_level(t0)
t = 0.0
while t <= 59.0:
    # the timer ticks once per second; capture runs at ~10 fps and may be a
    # fraction of a second behind the tick, so boundary frames carry noise
    T = min(59, max(0, 59 - round(t - 0.4)))
    mm, ss = divmod(T, 60)
    learner.feed(synth_timer_frame(f"{mm:02d}:{ss:02d}"), wall_time=t0 + t)
    t += 0.1
accepted = learner.solve()
assert sorted(accepted) == ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":"], sorted(accepted)
assert u.match_patch(accepted["7"], make_glyph("7")) > 0.6
print("5 OK: solver labels all 10 digits + ':' from the countdown")

# --- 7. regression: a short level with a late capture offset must never
#       learn wrong labels (the live run poisoned the store with 1==2, 6==7) ---
store7 = u.GlyphStore(path=os.path.join(tempfile.gettempdir(), "ui_templates_short_test.json"))
learner7 = u.TimerLearner(store7)
t0 = 1000.0
learner7.start_level(t0)
t = 0.0
while t <= 20.0:
    T = min(59, max(0, 59 - round(t - 0.6)))
    mm, ss = divmod(T, 60)
    learner7.feed(synth_timer_frame(f"{mm:02d}:{ss:02d}"), wall_time=t0 + t)
    t += 0.1
accepted7 = learner7.solve()
labels7 = sorted(accepted7)
for lab in labels7:
    if lab.isdigit():
        assert u.match_patch(accepted7[lab], make_glyph(lab)) > 0.6, (lab, labels7)
for i in range(len(labels7)):
    for j in range(i + 1, len(labels7)):
        assert u.match_patch(accepted7[labels7[i]], accepted7[labels7[j]]) < 0.9, (labels7, i, j)
print("6 OK: short-level labels are all correct (no phase collapse)")

# --- 7. persistence round-trip ---
store5 = u.GlyphStore()
for ch in "03":
    store5.add(ch, make_glyph(ch))
path = os.path.join(tempfile.gettempdir(), "ui_templates_test.json")
store5.save(path)
store6 = u.GlyphStore()
store6.load(path)
assert sorted(store6.templates) == sorted(store5.templates)
assert store6.match(make_glyph("0")) == "0"
print("7 OK: template persistence round-trip")

print("\nAll ui_ocr tests passed.")
