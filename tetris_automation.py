import cv2
import numpy as np
import pyautogui
import time
import mss
import keyboard
import os
import sys
import ctypes
from collections import defaultdict

import ui_ocr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BLOCKS_DIR = os.path.join(SCRIPT_DIR, "Blocks")

# === FILE LOGGING ===
# Mirror all console output into bot.log so a run can be audited afterwards
# (the terminal window scrolls away and we kept missing the win/claim lines).
# Rotate once past 2 MB so the log cannot grow without bound.
_LOG_PATH = os.path.join(SCRIPT_DIR, "bot.log")
try:
    if os.path.getsize(_LOG_PATH) > 2 * 1024 * 1024:
        os.replace(_LOG_PATH, _LOG_PATH + ".old")
except OSError:
    pass
_LOG_STREAM = open(_LOG_PATH, "a", encoding="utf-8", buffering=1)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            try:
                s.write(text)
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


sys.stdout = _Tee(sys.__stdout__, _LOG_STREAM)
sys.stderr = _Tee(sys.__stderr__, _LOG_STREAM)

# === HARDCODED REFERENCE (from start_btn.png / game_region.png analysis) ===
# These are relative offsets from the start screen's top-left corner.
# Cell centers were verified against the teal dotted grid lines of the field.
REF_GAME_LEFT = 531
REF_GAME_TOP = 185
REF_GAME_W = 915
REF_GAME_H = 783
REF_CELL_CENTERS_X = [85, 154, 222, 291, 360, 428, 497, 565]
REF_CELL_CENTERS_Y = [75, 144, 213, 281, 350, 418, 487, 556, 624, 693]
REF_BTN_CENTER = (988, 512)  # cyan button center in start_btn.png

GRID_COLS = 8
GRID_ROWS = 10

# Next-piece preview: two colored squares in the right panel (top), held by a
# character. Centers are in game-window crop coordinates (0,0 = game_left/game_top).
# Verified against game_region.png: right panel at x=600..915, domino cells at
# crop (760,114) and (799,114).
PREVIEW_CELLS_CROP = [(760, 114), (799, 114)]
PREVIEW_SAMPLE_HALF = 18

# Colors
EMPTY_COLOR = (52, 32, 34)
BG_COLOR = (33, 29, 26)
COLOR_TOL = 40
BG_TOL = 10  # tight for bg gap
_EMPTY_ARR = np.array(EMPTY_COLOR, dtype=np.int16)
_BG_ARR = np.array(BG_COLOR, dtype=np.int16)

# === DYNAMIC SCREEN COORDINATES ===
screen_origin_x = 0     # top-left of start screen on current display
screen_origin_y = 0
SCALE = 1.0             # render scale vs the 1920x1080 reference (1.0 = native)
game_left = REF_GAME_LEFT
game_top = REF_GAME_TOP
game_w = REF_GAME_W
game_h = REF_GAME_H
col_centers = list(REF_CELL_CENTERS_X)
row_centers = list(REF_CELL_CENTERS_Y)


def _px(v):
    """Scale a reference-pixel value to the current render scale."""
    return int(round(v * SCALE))

# One shared MSS session (creating it per grab is slow).
_sct = mss.MSS()


def grab_monitor(monitor_id=1):
    """Grab a full monitor frame through the shared MSS session."""
    return cv2.cvtColor(np.array(_sct.grab(_sct.monitors[monitor_id])), cv2.COLOR_BGRA2BGR)


def grab_rect(left, top, width, height):
    """Grab a screen rect through the shared MSS session."""
    return cv2.cvtColor(np.array(_sct.grab({"left": left, "top": top,
                                            "width": width, "height": height})),
                        cv2.COLOR_BGRA2BGR)


# Reference Start button geometry (used to estimate render scale from the cyan
# button fallback): 153x44 px, center at REF_BTN_CENTER.
REF_BTN_W = 153
_ORIGIN_SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]


def _match_start_at_scale(screen, tpl, s):
    """Match a resized copy of the start screen; returns (score, x, y) or None."""
    th, tw = tpl.shape[:2]
    r = cv2.resize(tpl, (max(1, int(round(tw * s))), max(1, int(round(th * s)))))
    if r.shape[0] > screen.shape[0] or r.shape[1] > screen.shape[1]:
        return None
    res = cv2.matchTemplate(screen, r, cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    return mv, ml[0], ml[1]


def find_game_origin():
    """Find where the game screen is on the current display by locating the
    start screen. Searches at several render scales so a non-1920x1080 window
    is detected too: the best scale becomes the global SCALE."""
    global screen_origin_x, screen_origin_y, SCALE
    screen = grab_monitor()

    tpl = cv2.imread(os.path.join(SCRIPT_DIR, "start_btn.png"))
    if tpl is not None:
        best = (0.0, 0, 0, 1.0)
        for s in _ORIGIN_SCALES:
            r = _match_start_at_scale(screen, tpl, s)
            if r is not None and r[0] > best[0]:
                best = (r[0], r[1], r[2], s)
        # refine the winning scale with a fine grid
        bs = best[3]
        for s in [bs + 0.01 * i for i in range(-6, 7)]:
            if s <= 0.4 or s >= 2.0 or s == bs:
                continue
            r = _match_start_at_scale(screen, tpl, s)
            if r is not None and r[0] > best[0]:
                best = (r[0], r[1], r[2], s)
        mv, ox, oy, sc = best
        if mv > 0.8:
            screen_origin_x, screen_origin_y = int(ox), int(oy)
            SCALE = max(0.5, min(2.0, sc))
            print(f"Found game screen at ({screen_origin_x}, {screen_origin_y}) scale={SCALE:.2f} match={mv:.2f}")
            return True

    btn = find_cyan_button(screen)
    if btn is not None:
        cx, cy, w, _ = btn
        SCALE = max(0.5, min(2.0, w / REF_BTN_W))
        screen_origin_x = int(cx - REF_BTN_CENTER[0] * SCALE)
        screen_origin_y = int(cy - REF_BTN_CENTER[1] * SCALE)
        print(f"Estimated game screen origin from cyan button: ({screen_origin_x}, {screen_origin_y}) scale={SCALE:.2f}")
        return True

    print("Could not find game screen, using default coordinates")
    screen_origin_x, screen_origin_y = 0, 0
    SCALE = 1.0
    return False


def update_coords():
    global game_left, game_top, game_w, game_h, col_centers, row_centers
    game_left = screen_origin_x + _px(REF_GAME_LEFT)
    game_top = screen_origin_y + _px(REF_GAME_TOP)
    game_w = _px(REF_GAME_W)
    game_h = _px(REF_GAME_H)
    col_centers = [game_left + _px(x) for x in REF_CELL_CENTERS_X]
    row_centers = [game_top + _px(y) for y in REF_CELL_CENTERS_Y]


# === UTILITY ===

# Remove pyautogui's built-in per-call pause (default 0.1s slows every click).
pyautogui.PAUSE = 0


def press_key(key, hold=0.05):
    """Send a discrete key press that games actually register.

    pyautogui.press() does keyDown+keyUp back-to-back within microseconds;
    games that poll input per frame (16-33ms) never see the key as "down".
    The working bots (flappy, Mission inputer) hold the key for a few frames:
    keyDown -> sleep(hold) -> keyUp.
    hold is kept short enough to avoid auto-repeat (no movement overrun)."""
    pyautogui.keyDown(key)
    time.sleep(hold)
    pyautogui.keyUp(key)


def restore_focus():
    """Return keyboard focus to the game window.

    The console running start.bat can steal focus; then pyautogui key events
    go to the console and the game never receives them. Clicking a neutral
    spot inside the game window (the right-side preview panel, not the field)
    re-focuses it without touching the play area."""
    px = game_left + 800
    py_ = game_top + 100
    try:
        pyautogui.click(px, py_)
    except Exception:
        pass


def minimize_console():
    """Minimize this script's own console window (the window running start.bat)
    so it never steals keyboard focus from the game. Pattern from the working
    bots (coin-match / flappy rocket): GetConsoleWindow + ShowWindow(hwnd, 6)."""
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 6)
    except Exception:
        pass


def color_similar(c1, c2, tol=COLOR_TOL):
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(c1, c2))


def is_empty(c):
    return color_similar(c, EMPTY_COLOR)


def is_bg(c):
    return color_similar(c, BG_COLOR, BG_TOL)


def is_occupied(c):
    return not (is_empty(c) or is_bg(c))


def _hex(c):
    """Compact BGR->hex serialization for [replay] log lines."""
    return "%02x%02x%02x" % tuple(int(v) for v in c)

CELL_CROP_SIZE = 54
TEMPLATE_MATCH_THRESHOLD = 0.5
HIST_MATCH_THRESHOLD = 0.75
HIST_BINS = [8, 8, 8]
HIST_RANGES = [0, 180, 0, 256, 0, 256]


def extract_histogram(cell_img):
    """HSV color histogram (invariant to small pixel shifts)."""
    hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, HIST_BINS, HIST_RANGES)
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


class BlockMatcher:
    """Match cell images against known templates (template + HSV histogram)."""

    def __init__(self):
        self.templates = []  # list of dicts: {'img', 'hist', 'color', 'label'}

    def register(self, cell_img, color, label=""):
        """Register a new block type (skips if already registered)."""
        for t in self.templates:
            if self._is_match(t, cell_img):
                return t['color']
        self.templates.append({
            'img': cell_img.copy(),
            'hist': extract_histogram(cell_img),
            'color': tuple(color),
            'label': label,
        })
        return tuple(color)

    def match(self, cell_img):
        """Find best matching template. Returns (color, best_score) or (None, 0)."""
        hist = extract_histogram(cell_img)
        best_color = None
        best_score = 0.0
        for t in self.templates:
            tm = self._template_score(t['img'], cell_img)
            hs = self._hist_score(t['hist'], hist)
            score = max(tm, hs)
            if score > best_score:
                best_score = score
                best_color = t['color']
            if best_score >= 0.98:
                break  # essentially perfect — stop scanning the rest
        if best_color is None or best_score < TEMPLATE_MATCH_THRESHOLD:
            return None, best_score
        return best_color, best_score

    def _is_match(self, t, cell_img):
        tm = self._template_score(t['img'], cell_img)
        if tm >= TEMPLATE_MATCH_THRESHOLD:
            return True
        hist = extract_histogram(cell_img)
        hs = self._hist_score(t['hist'], hist)
        return hs >= HIST_MATCH_THRESHOLD

    def _template_score(self, img_a, img_b):
        """Normalized cross-correlation."""
        if img_a.shape != img_b.shape:
            return 0.0
        result = cv2.matchTemplate(img_a, img_b, cv2.TM_CCOEFF_NORMED)
        return float(result[0, 0])

    def _hist_score(self, hist_a, hist_b):
        return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))


def crop_cell(img_bgr, row, col):
    """Crop a square region from the center of a cell."""
    cy = row_centers[row] - game_top
    cx = col_centers[col] - game_left
    half = CELL_CROP_SIZE // 2
    return img_bgr[cy - half:cy + half, cx - half:cx + half].copy()


# Shared block matcher instance
block_matcher = BlockMatcher()

# === END-OF-LEVEL DETECTION (coin_bot style) ===
# coin_bot's pattern works every time: the end button is found purely by its
# cyan HSV mask, and the round is over when the board is gone and that button
# appears. Win vs loss is only a LABEL — the action is always the same (click
# the button, stop, wait for F6), so a wrong label can never lose a level.
# The old heuristics (region-template match against win.png + a "bright band
# above the button" test) both false-positived on the current skin: a real LOSS
# scored 0.858 vs win.png and had the bright band too. Replaced by comparing the
# LIVE BUTTON's own content against a win-button crop (win.png "Claim reward")
# and a loss-button crop (Blocks/loss_button.png "To games") with
# brightness/scale-invariant TM_CCOEFF_NORMED.
WIN_TEMPLATE = cv2.imread(os.path.join(SCRIPT_DIR, "win.png"))
WIN_BTN_REGION = (796, 614, 318, 52)  # "Claim reward" button in win.png
_loss_tpl_path = os.path.join(BLOCKS_DIR, "loss_button.png")
if not os.path.exists(_loss_tpl_path):
    _loss_tpl_path = os.path.join(BLOCKS_DIR, "frame_end_of_level.png")
LOSS_BTN_TEMPLATE = cv2.imread(_loss_tpl_path)

WIN_BTN_MIN_W = 220          # Start is ~153px wide; Claim / 'To games' ~288-318px
WIN_BTN_MIN_ASPECT = 4.5     # Start ~3.5, a run of colored cells ~2-3, Claim ~6
WIN_BTN_MAX_ASPECT = 8.0
END_BTN_FRAMES_REQUIRED = 3  # button must persist several frames before we act
BTN_MATCH_WIN = 0.85         # live button must match a reference this well
BTN_MATCH_EDGE = 0.10        # ... and beat the other reference by this margin

_end_button_frames = 0
_win_btn_tpl_cache = None


def _win_btn_template():
    """Cached "Claim reward" button crop from win.png (a 1:1 reference image,
    so the crop region is NOT scaled; _btn_match resizes the live button to
    match regardless of render scale)."""
    global _win_btn_tpl_cache
    if _win_btn_tpl_cache is None and WIN_TEMPLATE is not None:
        x, y, w, h = WIN_BTN_REGION
        _win_btn_tpl_cache = WIN_TEMPLATE[y:y + h, x:x + w]
    return _win_btn_tpl_cache


def _end_button_region():
    """Game window plus a margin, where the end-of-level button must live."""
    m = _px(60)
    return (max(0, game_left - m), max(0, game_top - m),
            game_w + 2 * m, game_h + 2 * m)


def _looks_like_end_button(screen, btn):
    """Filter: wide cyan button at the bottom of the field area (where Claim
    and 'To games' appear). Rejects the narrow Start button and cell runs."""
    cx, cy, w, h = btn
    if w < _px(WIN_BTN_MIN_W) or h <= 0:
        return False
    aspect = w / h
    if aspect < WIN_BTN_MIN_ASPECT or aspect > WIN_BTN_MAX_ASPECT:
        return False
    if cy < game_top + game_h * 0.45:
        return False
    return True


def _btn_match(screen, btn, tpl):
    """Brightness/scale-invariant match of the LIVE BUTTON content against a
    reference button crop (TM_CCOEFF_NORMED). The crop covers only the button,
    not the text around it, so a dimmer or brighter version of the same button
    still matches (the old region match did not)."""
    if tpl is None:
        return 0.0
    cx, cy, w, h = btn
    x0 = max(0, int(cx - w / 2))
    x1 = min(screen.shape[1], int(cx + w / 2))
    y0 = max(0, int(cy - h / 2))
    y1 = min(screen.shape[0], int(cy + h / 2))
    live = screen[y0:y1, x0:x1]
    if live.shape[0] < 10 or live.shape[1] < 10:
        return 0.0
    if live.shape[:2] != tpl.shape[:2]:
        live = cv2.resize(live, (tpl.shape[1], tpl.shape[0]))
    res = cv2.matchTemplate(live, tpl, cv2.TM_CCOEFF_NORMED)
    return float(res[0, 0])


def _save_button_crop(screen, btn, label):
    """Persist the detected button for debugging/calibration. loss_button.png is
    the FIXED 'To games' reference (seeded from frame_end_of_level.png) and is
    never overwritten here, so a misclassification can't poison the template."""
    cx, cy, w, h = btn
    x0 = max(0, int(cx - w / 2))
    x1 = min(screen.shape[1], int(cx + w / 2))
    y0 = max(0, int(cy - h / 2))
    y1 = min(screen.shape[0], int(cy + h / 2))
    crop = screen[y0:y1, x0:x1]
    if crop.size == 0:
        return
    cv2.imwrite(os.path.join(BLOCKS_DIR, "end_button_%s.png" % label), crop)


def classify_end(screen, btn):
    """'win'/'loss'/'unknown' from the live button's own content vs the win and
    loss reference buttons. Behavior never depends on the result: a level end is
    always handled by clicking the button and stopping, so a wrong label can
    only affect the log message."""
    w = _btn_match(screen, btn, _win_btn_template())
    l = _btn_match(screen, btn, LOSS_BTN_TEMPLATE)
    if l >= BTN_MATCH_WIN and l - w >= BTN_MATCH_EDGE:
        return 'loss'
    if w >= BTN_MATCH_WIN and w - l >= BTN_MATCH_EDGE:
        return 'win'
    return 'unknown'


def _end_button_now(screen=None):
    """Single-frame check for a wide end-of-level cyan button. Returns
    (btn, label) or None. Searches the game window first, then the full screen
    (coin_bot style). The button is found by its cyan HSV mask, so a moved
    window or a disappeared field does not break detection."""
    if screen is None:
        screen = capture_full()
    btn = find_cyan_button(screen, region=_end_button_region())
    if btn is None or not _looks_like_end_button(screen, btn):
        btn = find_cyan_button(screen)
        if btn is None or not _looks_like_end_button(screen, btn):
            return None
    label = classify_end(screen, btn)
    try:
        _save_button_crop(screen, btn, label)
    except Exception:
        pass
    return btn, label


def find_end_button(screen=None):
    """Consecutive-frame version of _end_button_now for the play loop, so a
    transient cyan element can never trigger the end-of-level action."""
    global _end_button_frames
    res = _end_button_now(screen)
    if res is None:
        _end_button_frames = 0
        return None
    _end_button_frames += 1
    if _end_button_frames < END_BTN_FRAMES_REQUIRED:
        return None
    return res


def capture_game_region():
    return grab_rect(game_left, game_top, game_w, game_h)


def capture_full():
    return grab_monitor()


# === START BUTTON ===
# Same approach as the Mission bot (HSV mask + morphology + contours).
# Start (153x44, aspect ~3.5) and Claim (318x52, aspect ~6.1) are both WIDE
# buttons. Full-screen searching picked up a tall cyan desktop element
# (229x189, aspect 1.21) that had a larger area than the real Claim button.
# So the search is restricted to the game window and the aspect range is
# tightened so only wide, button-like shapes qualify.
BTN_MIN_AREA = 1500
BTN_MIN_ASPECT = 2.5
BTN_MAX_ASPECT = 8.0


def find_cyan_button(frame, region=None):
    """Find the cyan button (Start/Claim). Returns (cx, cy, w, h) or None.
    `region` = (x, y, w, h) in frame coords to restrict the search (e.g. the
    game window) so cyan elements on the rest of the desktop are never picked."""
    if region is not None:
        rx, ry, rw, rh = region
        frame = frame[ry:ry + rh, rx:rx + rw]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (78, 80, 80), (105, 255, 255))
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < BTN_MIN_AREA * SCALE * SCALE:
            continue
        aspect = w / h if h > 0 else 0
        if aspect < BTN_MIN_ASPECT or aspect > BTN_MAX_ASPECT:
            continue
        if area > best_area:
            best_area = area
            if region is not None:
                best = (rx + x + w // 2, ry + y + h // 2, w, h)
            else:
                best = (x + w // 2, y + h // 2, w, h)
    return best


def _game_region():
    return (game_left, game_top, game_w, game_h)


def click_start():
    """Find and click the cyan Start button inside the game window.
    Wide buttons (>=220px, i.e. Claim / 'To games') are NEVER treated as Start:
    clicking 'To games' during initialization locked the bot into a useless
    countdown wait on the game-over screen."""
    btn = find_cyan_button(capture_full(), region=_game_region())
    if btn is not None:
        cx, cy, w, h = btn
        if w >= _px(220):
            print(f"  Wide cyan button ({w}x{h}) is NOT Start — skipping")
            return False
        pyautogui.click(cx, cy)
        print(f"Clicked start button at ({cx},{cy}) {w}x{h}")
        return True
    return False


# === GRID ===

# Teal dotted lines that divide the field cells
TEAL_LO = (30, 70, 90)   # B,G,R
TEAL_HI = (65, 140, 160)


def _find_peaks(proj, thresh_frac=0.3, min_sep=25):
    """Find peak centers in a 1D projection above a fraction of the max."""
    n = len(proj)
    mx = int(proj.max())
    if mx <= 0:
        return []
    thresh = mx * thresh_frac
    peaks = []
    i = 0
    while i < n:
        if proj[i] > thresh:
            j = i
            while j < n and proj[j] > thresh:
                j += 1
            peaks.append((i + j) // 2)
            i = j
        else:
            i += 1
    merged = []
    for p in peaks:
        if merged and p - merged[-1] < min_sep:
            continue
        merged.append(p)
    return merged


def _fit_regular_peaks(peaks, expected_count):
    """Return exactly expected_count regularly-spaced line positions, or None."""
    peaks = sorted(set(int(p) for p in peaks))
    if len(peaks) < 2:
        return None
    best = None
    best_score = 1e18
    spacing_lo, spacing_hi = _px(50), _px(90)
    tol = _px(8)
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            spacing = (peaks[j] - peaks[i]) / (j - i)
            if spacing < spacing_lo or spacing > spacing_hi:
                continue
            start = peaks[i] - i * spacing
            pred = [start + k * spacing for k in range(expected_count)]
            used = [False] * len(peaks)
            matched = 0
            err = 0.0
            for p in pred:
                dmin = 1e9
                kmin = -1
                for k, q in enumerate(peaks):
                    if used[k]:
                        continue
                    d = abs(q - p)
                    if d < dmin:
                        dmin = d
                        kmin = k
                if dmin < tol:
                    used[kmin] = True
                    matched += 1
                err += min(dmin, 12)
            extra = sum(1 for u in used if not u)
            score = err + extra * 40 - matched * 5
            if score < best_score:
                best_score = score
                best = (start, spacing)
    if best is None:
        return None
    start, spacing = best
    return [start + k * spacing for k in range(expected_count)]


def detect_grid(img):
    """Detect the 8x10 cell grid from the teal dotted lines.
    Returns (xs, ys) crop-relative cell centers or (None, None) on failure."""
    b = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)
    teal = ((b >= TEAL_LO[0]) & (b <= TEAL_HI[0]) &
            (g >= TEAL_LO[1]) & (g <= TEAL_HI[1]) &
            (r >= TEAL_LO[2]) & (r <= TEAL_HI[2]))

    # Vertical lines: field x-range only (exclude right panel / next-piece area)
    field_x0, field_x1 = _px(35), _px(612)
    col_proj = teal[:, field_x0:field_x1].sum(axis=0).astype(np.int32)
    xpeaks = [p + field_x0 for p in _find_peaks(col_proj)]
    xlines = _fit_regular_peaks(xpeaks, 9)
    if xlines is None:
        return None, None

    # Horizontal lines: exclude header (y > 55), restrict to field x-range
    sub = teal[_px(55):, field_x0:field_x1]
    row_proj = sub.sum(axis=1).astype(np.int32)
    ypeaks = [p + _px(55) for p in _find_peaks(row_proj)]
    ylines10 = _fit_regular_peaks(ypeaks, 10)
    if ylines10 is None:
        return None, None
    spacing = float(np.median(np.diff(ylines10)))
    top = ylines10[0] - spacing
    if top < _px(12) or top > _px(90):
        return None, None
    ylines = [top] + ylines10

    xs = [(xlines[i] + xlines[i + 1]) / 2 for i in range(8)]
    ys = [(ylines[i] + ylines[i + 1]) / 2 for i in range(10)]
    return xs, ys


def apply_detected_grid(xs, ys):
    """Convert crop-relative centers to screen coordinates and apply them."""
    global col_centers, row_centers
    col_centers = [game_left + int(round(x)) for x in xs]
    row_centers = [game_top + int(round(y)) for y in ys]


def read_cell_color(img, row, col):
    """Sample a grid of points across the cell, return the most common non-bg color.
    A cell counts as occupied only if enough samples differ from empty/bg — a few
    edge-shadow pixels (e.g. 4/64) must not turn an empty cell into a block."""
    cy = row_centers[row] - game_top
    cx = col_centers[col] - game_left
    # Same 8x8 sample lattice as the old dy/dx loop, but vectorized: per-sample
    # tolerance test is "max per-channel abs diff", identical to color_similar().
    pts = img[cy - 28:cy + 29:8, cx - 28:cx + 29:8].reshape(-1, 3).astype(np.int16)
    bg = np.abs(pts - _BG_ARR).max(axis=1) <= BG_TOL
    empty = np.abs(pts - _EMPTY_ARR).max(axis=1) <= COLOR_TOL
    colors = pts[~(bg | empty)]
    if colors.shape[0] < max(8, pts.shape[0] * 0.2):
        b, g, r_ = img[cy, cx]
        return (int(b), int(g), int(r_))
    # Quantize to 30-unit bins, find the most populous bin
    q = (colors // 30) * 30
    keys, counts = np.unique(q, axis=0, return_counts=True)
    best = colors[(q == keys[counts.argmax()]).all(axis=1)]
    return tuple(int(v) for v in best.mean(axis=0))


def read_grid(img):
    grid = []
    for r in range(GRID_ROWS):
        rdata = []
        for c in range(GRID_COLS):
            color = read_cell_color(img, r, c)
            if is_occupied(color):
                # Try block matcher
                cell_img = crop_cell(img, r, c)
                matched_color, score = block_matcher.match(cell_img)
                if matched_color is not None:
                    rdata.append(matched_color)
                else:
                    rdata.append(color)
            else:
                rdata.append(color)
        grid.append(rdata)
    return grid


def detect_preview_colors(img):
    """Read the colors of the two preview squares (next piece) from the right
    panel. Returns (color_a, color_b) or None if either square is unreadable."""
    colors = []
    half = _px(PREVIEW_SAMPLE_HALF)
    step = max(1, _px(6))
    for cx, cy in ((_px(v[0]), _px(v[1])) for v in PREVIEW_CELLS_CROP):
        pts = []
        for dy in range(-half, half + 1, step):
            for dx in range(-half, half + 1, step):
                b, g, r_ = img[cy + dy, cx + dx]
                c = (int(b), int(g), int(r_))
                if not is_bg(c) and not is_empty(c):
                    pts.append(c)
        if len(pts) < 4:
            return None
        bins = {}
        for c in pts:
            q = (c[0] // 30 * 30, c[1] // 30 * 30, c[2] // 30 * 30)
            bins.setdefault(q, []).append(c)
        best = max(bins.values(), key=len)
        colors.append(tuple(int(np.mean([c[i] for c in best])) for i in range(3)))
    return tuple(colors)


# === PIECE DETECTION ===

def find_all_blocks(grid):
    """Return list of (row, col, color) for every occupied cell."""
    blocks = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            clr = grid[r][c]
            if is_occupied(clr):
                blocks.append((r, c, tuple(clr)))
    return blocks


def find_falling_piece(grid):
    """
    Find the currently falling piece.
    Pieces are 2 connected cells (domino). They can be same or different colors.
    The falling piece is at the top of the board.
    Initial board cells are excluded from connectivity — they are not falling.
    """
    blocks = find_all_blocks(grid)
    if not blocks:
        return None

    # Filter out initial (pre-placed) cells
    moving_blocks = [(r, c, clr) for r, c, clr in blocks if (r, c) not in initial_set]

    if not moving_blocks:
        return None

    # Build connectivity graph ONLY for non-initial cells
    block_set = set((r, c) for r, c, _ in moving_blocks)
    visited = set()
    pieces = []

    for r, c, clr in moving_blocks:
        if (r, c) in visited:
            continue
        stack = [(r, c)]
        piece_cells = []
        while stack:
            cr, cc = stack.pop()
            if (cr, cc) in visited:
                continue
            visited.add((cr, cc))
            piece_cells.append((cr, cc))
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = cr+dr, cc+dc
                if (nr, nc) in block_set and (nr, nc) not in visited:
                    stack.append((nr, nc))
        if piece_cells:
            colors = [grid[r][c] for r, c in piece_cells]
            pieces.append({"cells": piece_cells, "colors": colors})

    if not pieces:
        return None

    # Sort by topmost row so we grab the current (uppermost) piece.
    pieces.sort(key=lambda p: min(r for r, _ in p["cells"]))

    # A domino is still controllable while ANY of its cells has empty space
    # below it (i.e. it is still falling). Limiting this to rows 0-2 made the
    # bot blind to pieces the game spawns in the central columns 3-4 faster
    # than the bot can place them: they sank below row 2, stopped being
    # 'falling', and piled into an uncontrollable column.
    for p in pieces:
        if len(p["cells"]) != 2:
            continue
        min_row = min(r for r, _ in p["cells"])
        if min_row >= GRID_ROWS - 1:
            continue  # resting on the floor
        for r, c in p["cells"]:
            if r + 1 < GRID_ROWS and (is_empty(grid[r + 1][c]) or is_bg(grid[r + 1][c])):
                return p
    return None


def find_unsupported_cells(grid):
    """Occupied cells (not part of the initial board) with empty space directly below.
    These are still falling — the current piece mid-drop, a leftover half of a split
    domino, or collapsing blocks after a line clear. All of them can be accelerated
    with the DOWN key to save timer time."""
    cells = []
    for r in range(GRID_ROWS - 1):
        for c in range(GRID_COLS):
            if (r, c) in initial_set:
                continue
            if not is_occupied(grid[r][c]):
                continue
            below = grid[r + 1][c]
            if is_empty(below) or is_bg(below):
                cells.append((r, c))
    return cells


def rotate_piece(cells, colors):
    """Rotate a domino WITH its cell↔color mapping, matching the game's
    clockwise rotation. Observed in-game: an H domino [left, right] rotated up
    becomes V [right-top, left-bottom] — the RIGHT cell ends up on top.
    A naive rotation maps the colors the other way, so the planner's simulated
    colors landed upside-down ('the last piece placed reversed' bug)."""
    (r1, c1), (r2, c2) = sorted(cells)
    if r1 == r2:
        # H → V (CW): right cell (c2) goes up, left cell (c1) goes down
        return [(r1, c1), (r1 + 1, c1)], [colors[1], colors[0]]
    else:
        # V → H (CW): top cell (r1) goes right, bottom cell (r1+1) goes left
        return [(r1, c1), (r1, c1 + 1)], [colors[1], colors[0]]


# === INITIAL BOARD (pre-placed blocks) ===

initial_cells = []  # list of {"row": r, "col": c, "color": (b,g,r)}

# Set of (row,col) tuples for fast lookup of initial cells
initial_set = set()


def learn_initial_board(img=None, exclude_cells=None):
    """Capture the grid immediately after game start.
    All occupied cells at this moment are pre-placed blocks.
    exclude_cells: set of (r,c) to skip (e.g. the first falling piece)."""
    global initial_cells, initial_set
    if img is None:
        img = capture_game_region()
    grid = read_grid(img)
    if exclude_cells is None:
        exclude_cells = set()

    _init_empty_streak.clear()
    initial_cells = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if (r, c) in exclude_cells:
                continue
            if is_occupied(grid[r][c]):
                color = tuple(grid[r][c])
                initial_cells.append({"row": r, "col": c, "color": color})
                # Register as template for future matching
                cell_img = crop_cell(img, r, c)
                block_matcher.register(cell_img, color, f"init_{r}_{c}")

    initial_set = set((ic["row"], ic["col"]) for ic in initial_cells)

    print(f"Initial board: {len(initial_cells)} pre-placed cells")
    # Group by color for strategy
    by_color = defaultdict(list)
    for ic in initial_cells:
        by_color[ic["color"]].append((ic["row"], ic["col"]))
    for color, cells in sorted(by_color.items(), key=lambda kv: -len(kv[1])):
        print(f"  Color {color}: {len(cells)} cells at {cells}")
    return initial_cells


_init_empty_streak = {}  # {(row,col): consecutive reads where the init cell was empty}


def reconcile_initial_cells(grid):
    """Drop initial cells that have been matched and cleared from the board.

    When a match consumes an init block, the cell disappears from the grid but
    stays in `initial_set`/`initial_cells`. That dead entry then keeps paying
    init bonuses (grow-below / column / manhattan / INIT_MATCH_BONUS) for
    placements near the cleared spot, steering the planner into columns whose
    init is already done (observed live: after the col-6 init was matched, the
    next piece still saw a +120 dead-init bonus on col 5-6 and abandoned the
    still-alive init at col 0). A cell is only dropped after it reads EMPTY
    for several consecutive frames, so transient clear-animation reads cannot
    remove a live init."""
    global initial_set
    if not initial_cells:
        return
    removed = []
    for ic in list(initial_cells):
        r, c = ic["row"], ic["col"]
        empty = not is_occupied(grid[r][c]) if 0 <= r < GRID_ROWS and 0 <= c < GRID_COLS else True
        key = (r, c)
        if empty:
            _init_empty_streak[key] = _init_empty_streak.get(key, 0) + 1
        else:
            _init_empty_streak[key] = 0
        if _init_empty_streak.get(key, 0) >= 3:
            removed.append(ic)
            _init_empty_streak.pop(key, None)
    if removed:
        initial_cells[:] = [ic for ic in initial_cells if ic not in removed]
        initial_set = set((ic["row"], ic["col"]) for ic in initial_cells)
        for ic in removed:
            print(f"  [init] cell ({ic['row']},{ic['col']}) was matched/cleared — removed from initial set")


# === PLACEMENT EVALUATION ===

def simulate_drop(grid, cells):
    # Occupied cells block the fall; empty AND bg cells are both open space,
    # matching find_falling_piece / find_unsupported_cells. (The old is_empty
    # check treated bg as solid: a piece resting on a bg-colored cell looked
    # placed to the planner but "still falling" to the tracker.)
    cells = list(dict.fromkeys(cells))
    for r, c in cells:
        if not (0 <= r < GRID_ROWS and 0 <= c < GRID_COLS):
            return None
        if is_occupied(grid[r][c]):
            return None
    while True:
        next_cells = [(r+1, c) for r, c in cells]
        for r, c in next_cells:
            if r >= GRID_ROWS:
                return cells
            if is_occupied(grid[r][c]):
                return cells
        cells = next_cells


def match_runs(grid):
    """List of maximal same-color runs of length >= 4 (each run a list of
    (r, c) cells), horizontal and vertical. Single shared scan: the line count
    of a run of length L is (L - 3) — a plain 4-match is one line, a 5/6/7/8
    run is worth 2/3/4/5 (the game pays far more for a longer match). The game
    clears matched lines AND drops the cells above (gravity), observed on live
    frames: after a row-9 blue 5-run cleared, cols 3-4 refilled from above. The
    planner must therefore evaluate the POST-CLEAR, POST-GRAVITY board."""
    runs = []
    for r in range(GRID_ROWS):
        c = 0
        while c < GRID_COLS:
            base = grid[r][c]
            if not is_occupied(base):
                c += 1
                continue
            end = c + 1
            while end < GRID_COLS and is_occupied(grid[r][end]) and color_similar(grid[r][end], base):
                end += 1
            if end - c >= 4:
                runs.append([(r, cc) for cc in range(c, end)])
            c = end
    for c in range(GRID_COLS):
        r = 0
        while r < GRID_ROWS:
            base = grid[r][c]
            if not is_occupied(base):
                r += 1
                continue
            end = r + 1
            while end < GRID_ROWS and is_occupied(grid[end][c]) and color_similar(grid[end][c], base):
                end += 1
            if end - r >= 4:
                runs.append([(rr, c) for rr in range(r, end)])
            r = end
    return runs


def apply_gravity(grid):
    """Compact every column downward (cells fall to the lowest free slot), as
    the real game does after a match clears. Returns a NEW grid."""
    out = [[EMPTY_COLOR] * GRID_COLS for _ in range(GRID_ROWS)]
    for c in range(GRID_COLS):
        bottom = GRID_ROWS - 1
        for r in range(GRID_ROWS - 1, -1, -1):
            if is_occupied(grid[r][c]):
                out[bottom][c] = grid[r][c]
                bottom -= 1
    return out


def column_heights(grid):
    """Return height of each column (0 = empty)."""
    heights = []
    for c in range(GRID_COLS):
        h = 0
        for r in range(GRID_ROWS):
            if is_occupied(grid[r][c]):
                h = GRID_ROWS - r
                break
        heights.append(h)
    return heights


def count_holes(grid):
    """Empty cells with at least one player-placed cell above in same column.
    Initial cells are ignored as 'blockers' — they sit on arbitrary rows and
    would create false holes above/below them."""
    holes = 0
    for c in range(GRID_COLS):
        found_player = False
        for r in range(GRID_ROWS):
            if (r, c) in initial_set:
                continue  # initial cells don't create holes above them
            if is_occupied(grid[r][c]):
                found_player = True
            elif found_player:
                holes += 1
    return holes


def compute_bumpiness(heights):
    """Sum of absolute differences between adjacent column heights."""
    return sum(abs(heights[i] - heights[i+1]) for i in range(len(heights)-1))


# Structural evaluation weights for eval_board(). Kept as module constants so
# the offline replay can A/B old vs new tuning against the same board history.
EVAL_LINE_BONUS = 300.0     # a completed 4-in-a-row match
EVAL_AGG_PENALTY = 3.0      # per cell of aggregate column height
EVAL_HOLE_PENALTY = 80.0    # per trapped empty cell
EVAL_BUMP_PENALTY = 4.0     # per unit of column-height difference (adjacent)
EVAL_COLOR_MIX = 30.0       # per extra distinct color in a column
EVAL_VERT_BONUS = 2.0       # per cell in a same-color vertical run
EVAL_VERT_RUN_CAP = 4       # stop counting a run once it is match-length
# Continuity (anti-jump): per cell of a contiguous same-color run that a placed
# cell EXTENDS (cells directly below it in the same column). The old planner
# scattered pieces across fresh columns instead of finishing the run it had
# started, so the board looked messy and matches rarely completed. This bonus
# makes the bot sit on a column until its same-color run pops (the win move).
EVAL_CONTINUITY = 8.0       # per cell of the run being extended

# Initial-cell preference. The game runs on a TIMER and an init match is worth
# ~3x a plain match, so the planner must commit to the init blocks over building
# fresh towers. These bonuses are deliberately LARGE — big enough to beat the
# structural penalties (holes -80, bumpiness -4, color-mix -30) that an awkward
# init-adjacent placement otherwise pays.
INIT_ADJ_BONUS = 40.0       # same-color orthogonal neighbor of an init
INIT_MANHATTAN_BONUS = 40.0  # same-color cell at manhattan distance 1 from an init
INIT_GROW_BELOW_BONUS = 50.0  # same-color cell below a same-color init (slide play)
INIT_COLUMN_BONUS = 30.0    # any same-color cell in an init's column (build the stack)
INIT_MATCH_BONUS = 600.0    # a completed line that uses an init: ~3x a plain match (+300)

# How the init-match bonus is counted. "run" = per maximal same-color run
# through an init, scaled (L-3) like the line count (current). "window" = per
# completed 4-cell window containing an init (the old behavior: a 5-run with
# an edge init paid once, a mid-run init paid twice). Kept as a switch so the
# offline replay (tests/replay_ab.py) can A/B the two against the same board
# history — same pattern as LOOKAHEAD_WEIGHT.
INIT_BONUS_MODE = "run"


def eval_board(grid):
    """Score the board for color-matching Tetris.
    Goal: complete 4-in-a-row matches of the same color AND keep the board
    low and flat. Lines (matches) are worth a lot; the structural terms
    (aggregate height, holes, bumpiness, color mixing) carry real weight so
    the planner prefers a flat, low board among equally-matchy options — a
    jagged skyline was what made the bot play badly (tall spikes, trapped
    gaps, desperate negative-score placements late in the level)."""
    # Single scan: completed runs give both the line count and the clear set.
    runs = match_runs(grid)
    lines = sum(max(0, len(run) - 3) for run in runs)

    # The game clears matched lines AND drops the cells above them (gravity),
    # so the structural terms must be evaluated on the board as the game would
    # leave it: completing a match removes its cells, the stack settles, and
    # the height/bumpiness drop — exactly why the planner should chase matches
    # rather than just pile cells up.
    #
    # Gravity is applied ONLY when a clear actually happened. Compact-ressing
    # an unchanged board would be fictional: a piece stacked on top of the init
    # (with empty rows beneath it) would be scored as if it had settled into a
    # flat bottom stack, hiding a real hole and rewarding mid-air towers.
    if runs:
        eval_grid = [row[:] for row in grid]
        for run in runs:
            for (r, c) in run:
                eval_grid[r][c] = EMPTY_COLOR
        eval_grid = apply_gravity(eval_grid)
    else:
        eval_grid = grid  # unchanged — no copy needed

    # Exclude initial cells from height/color-mix calcs
    if initial_set:
        hgrid = [row[:] for row in eval_grid]
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if (r, c) in initial_set:
                    hgrid[r][c] = EMPTY_COLOR
    else:
        hgrid = eval_grid

    heights = column_heights(hgrid)
    agg_height = sum(heights)
    holes = count_holes(eval_grid)
    bumpiness = compute_bumpiness(heights)

    # Color-mixing penalty: columns with multiple distinct colors are bad
    color_mix_penalty = 0
    for c in range(GRID_COLS):
        seen_colors = []
        for r in range(GRID_ROWS):
            cell = hgrid[r][c]
            if is_occupied(cell):
                matched = False
                for sc in seen_colors:
                    if color_similar(cell, sc):
                        matched = True
                        break
                if not matched:
                    seen_colors.append(cell)
        if len(seen_colors) > 1:
            color_mix_penalty += (len(seen_colors) - 1) * EVAL_COLOR_MIX

    # Vertical progress bonus: contiguous same-color stacks. The per-row
    # increment is capped at EVAL_VERT_RUN_CAP cells (a longer run is already
    # a completed match), so it rewards COLUMN building for future matches
    # without paying for pointless extra height on top of a finished run.
    vert_bonus = 0
    for c in range(GRID_COLS):
        run_len = 0
        prev_color = None
        for r in range(GRID_ROWS):
            cell = hgrid[r][c]
            if is_occupied(cell):
                if prev_color is not None and color_similar(cell, prev_color):
                    run_len += 1
                else:
                    run_len = 1
                prev_color = cell
            else:
                run_len = 0
                prev_color = None
            if run_len >= 2:
                vert_bonus += min(run_len, EVAL_VERT_RUN_CAP) * EVAL_VERT_BONUS

    # Structural terms dominate the choice between matchy-but-ugly placements:
    # a tall column (high agg), a trapped gap (hole) or a 3-step skyline jump
    # (bumpiness) all cost far more than the old light-touch weights allowed.
    score = (lines * EVAL_LINE_BONUS
             - agg_height * EVAL_AGG_PENALTY
             - holes * EVAL_HOLE_PENALTY
             - bumpiness * EVAL_BUMP_PENALTY
             - color_mix_penalty
             + vert_bonus)
    return score


def count_almost_matches(grid):
    """Count same-color runs in 4-cell windows that still have an empty slot.
    A 3-of-4 run is one placement away from a match. A 2-of-4 run is a future-
    match setup: two cells of a row already share a color, so one or two later
    pieces can complete the line (the current domino brings its own 2 cells).
    Pairs are worth much less than 3-runs so speculative floating stacks don't
    dominate the decision."""
    total = 0.0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS - 3):
            win = [grid[r][c + i] for i in range(4)]
            occ = [cl for cl in win if is_occupied(cl)]
            empties = 4 - len(occ)
            if empties == 0:
                continue
            if len(occ) >= 2 and all(color_similar(occ[0], o) for o in occ[1:]):
                total += 3.0 if len(occ) >= 3 else 0.5
    for c in range(GRID_COLS):
        for r in range(GRID_ROWS - 3):
            win = [grid[r + i][c] for i in range(4)]
            occ = [cl for cl in win if is_occupied(cl)]
            empties = 4 - len(occ)
            if empties == 0:
                continue
            if len(occ) >= 2 and all(color_similar(occ[0], o) for o in occ[1:]):
                total += 3.0 if len(occ) >= 3 else 0.5
    return total


def score_placement(grid, placed_cells, block_colors):
    """Score a placement: build resulting board, evaluate it, add adjacency bonus."""
    test = [row[:] for row in grid]
    for (r, c), color in zip(placed_cells, block_colors):
        test[r][c] = color

    score = eval_board(test)

    # Delta of "almost matches": reward moves that bring a 3-of-a-kind one
    # cell closer to completion, heavily penalize moves that break one.
    almost_delta = count_almost_matches(test) - count_almost_matches(grid)
    score += almost_delta * 35.0

    # Adjacency bonuses (check against original grid, not test — avoids self-adjacency)
    # Only same-color adjacency gives bonuses; different colors get nothing.
    for (r, c), color in zip(placed_cells, block_colors):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS:
                if is_occupied(grid[nr][nc]) and color_similar(grid[nr][nc], color):
                    score += 6  # same-color adjacency
                    if dr != 0:
                        score += 6  # vertical same-color bonus (build stacks)
                    if (nr, nc) in initial_set:
                        score += INIT_ADJ_BONUS  # same-color + initial bonus
        for ic in initial_cells:
            if abs(ic["row"] - r) + abs(ic["col"] - c) == 1:
                if color_similar(ic["color"], color):
                    score += INIT_MANHATTAN_BONUS
        # "Grow toward init from below" bonus: a cell in the same column as a
        # same-color init, at any row below it, builds the under-init stack
        # that a vertical match through the init is made of. Such cells are
        # only reachable via a lock-delay slide, so this steers the planner
        # toward the down-building strategy.
        for ic in initial_cells:
            if ic["col"] == c and r > ic["row"] and color_similar(ic["color"], color):
                score += INIT_GROW_BELOW_BONUS
        # Init column affinity: any same-color cell in an init's column (above
        # or below it) extends the vertical init match. Strong and unconditional
        # on position, so the planner commits to the init column even when the
        # first cell sits a few rows away and stacking there looks awkward.
        for ic in initial_cells:
            if ic["col"] == c and color_similar(ic["color"], color):
                score += INIT_COLUMN_BONUS

    # Continuity (anti-jump): a placed cell that lands directly on top of a
    # contiguous same-color run extends it toward a 4-match. Count only the
    # run directly below the cell (same column, same color, contiguous), so a
    # fresh stack elsewhere earns nothing and the planner stops abandoning the
    # column it was building. An init at the bottom of the run counts too —
    # stacking a same-color cell on the init column is exactly the +300 play.
    for (r, c), color in zip(placed_cells, block_colors):
        run_below = 0
        for rr in range(r + 1, GRID_ROWS):
            if is_occupied(grid[rr][c]) and color_similar(grid[rr][c], color):
                run_below += 1
            else:
                break
        score += run_below * EVAL_CONTINUITY

    # Bonus for completing a line that includes at least one initial cell.
    # In this game a match that uses an initial block is worth FAR more points
    # than a plain match, so it must dominate the score_placement decision.
    # "run" mode: per maximal run, scaled by length like the line count in
    # eval_board (a 5-run with an edge init pays 2x, an 8-run 5x). "window"
    # mode: the old per-4-cell-window count (position-dependent, inconsistent
    # with the line count). See INIT_BONUS_MODE.
    if INIT_BONUS_MODE == "window":
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS - 3):
                win = test[r][c:c + 4]
                if (all(is_occupied(x) for x in win)
                        and all(color_similar(win[0], x) for x in win[1:])
                        and any((r, cc) in initial_set for cc in range(c, c + 4))):
                    score += INIT_MATCH_BONUS
        for c in range(GRID_COLS):
            for r in range(GRID_ROWS - 3):
                win = [test[rr][c] for rr in range(r, r + 4)]
                if (all(is_occupied(x) for x in win)
                        and all(color_similar(win[0], x) for x in win[1:])
                        and any((rr, c) in initial_set for rr in range(r, r + 4))):
                    score += INIT_MATCH_BONUS
    else:
        for run in match_runs(test):
            if any(cell in initial_set for cell in run):
                score += max(0, len(run) - 3) * INIT_MATCH_BONUS

    # Center preference: slight bias toward middle columns
    avg_c = sum(c for _, c in placed_cells) / len(placed_cells)
    score -= abs(avg_c - 3.5) * 0.3

    return score


def best_next_improvement(board, next_colors):
    """Best score improvement the NEXT piece (a domino with the two preview
    colors) can bring to `board`, tried in both orientations. This is the
    lookahead term: it prefers current moves that leave the next piece able to
    complete/continue a match, and penalizes moves that box it in."""
    base = eval_board(board)
    best = base
    # A domino in either orientation, spawned at the top
    for cells in ([(0, 0), (0, 1)], [(0, 0), (1, 0)]):
        min_c = min(c for _, c in cells)
        max_c = max(c for _, c in cells)
        for offset in range(-min_c, GRID_COLS - max_c):
            moved = [(r, c + offset) for r, c in cells]
            placed = simulate_drop(board, moved)
            if placed is None:
                continue
            s = score_placement(board, placed, next_colors)
            if s > best:
                best = s
    return best - base


# Bounded 1-ply lookahead: how much the NEXT piece's prospects should count.
# Applied only to the top few placements (LOOKAHEAD_TOPK) so planning stays
# well under the piece's fall time. A positive weight makes the planner prefer
# moves that leave the next domino a good spot (future-match setup).
LOOKAHEAD_WEIGHT = 0.8
LOOKAHEAD_TOPK = 6

# Lock-delay slide: when the falling piece first touches a block / the floor,
# the game gives ~0.5s to slide it left/right before it locks. This lets a
# piece slip into a hole UNDER an existing block (e.g. under an init cell) —
# something a plain vertical drop can never reach. The planner tries every
# slide offset in [-MAX_SLIDE, MAX_SLIDE] for every drop column.
MAX_SLIDE = 2

# Slides only fire during the lock-delay window (~0.5s). If the timing misses,
# the piece locks at the pre-slide columns and the board model drifts. So a
# slide must PAY for itself: each step costs this much, and only the "grow
# toward init" bonus (see score_placement) justifies taking the risk.
SLIDE_PENALTY = 8.0


def find_best_placement(grid, piece, next_colors=None):
    cells = piece["cells"]
    colors = piece["colors"]

    clean = [row[:] for row in grid]
    for r, c in cells:
        clean[r][c] = EMPTY_COLOR

    # Generate rotations, tracking cell↔color mapping per rotation.
    rotations = [cells]
    rot_colors = [colors]
    cur_cells, cur_colors = cells, colors
    for _ in range(3):
        cur_cells, cur_colors = rotate_piece(cur_cells, cur_colors)
        if sorted(cur_cells) == sorted(rotations[0]):
            break
        rotations.append(cur_cells)
        rot_colors.append(cur_colors)

    best = {"offset": 0, "placed": None, "score": -1e9, "rotations": 0,
            "slide": 0, "drop_cols": None, "drop_rest": None}
    candidates = []

    for ri, rot in enumerate(rotations):
        rcolors = rot_colors[ri]
        min_c = min(c for _, c in rot)
        max_c = max(c for _, c in rot)
        for offset in range(-min_c, GRID_COLS - max_c):
            moved = [(r, c + offset) for r, c in rot]
            rest = simulate_drop(clean, moved)
            if rest is None:
                continue
            rest_cols = sorted(c for _, c in rest)

            for slide in range(-MAX_SLIDE, MAX_SLIDE + 1):
                # The piece drops in the pre-slide columns, touches at `rest`,
                # slides sideways, then FALLS to its final rest in the slid
                # column. Re-simulate that fall so `placed` is the piece's real
                # final position (a slid cell can have empty space below it).
                shifted = [(r, c + slide) for r, c in rest]
                placed = simulate_drop(clean, shifted)
                if placed is None:
                    continue

                score = score_placement(clean, placed, rcolors)
                score -= abs(slide) * SLIDE_PENALTY

                candidates.append((score, ri, offset, slide, placed, rest_cols, rest))

                if score > best["score"]:
                    best = {"offset": offset, "placed": placed, "score": score,
                            "rotations": ri, "slide": slide, "drop_cols": rest_cols,
                            "drop_rest": rest}

    candidates.sort(key=lambda x: -x[0])

    # Bounded 1-ply lookahead: full lookahead costs ~17x (best_next_improvement
    # evaluated for every candidate), too slow while the piece is falling fast.
    # Refining only the top few candidates costs ~0.2s and still steers toward
    # moves that leave the NEXT piece a good place to go (future-match setup).
    if next_colors is not None and LOOKAHEAD_WEIGHT > 0 and candidates:
        topk = candidates[:LOOKAHEAD_TOPK]
        refined = []
        for score, ri, offset, slide, placed, rest_cols, rest in topk:
            board_after = [row[:] for row in clean]
            for (r, c), col in zip(placed, rot_colors[ri]):
                board_after[r][c] = col
            imp = best_next_improvement(board_after, next_colors)
            refined.append((score + LOOKAHEAD_WEIGHT * imp, ri, offset, slide, placed, rest_cols, rest))
        refined.sort(key=lambda x: -x[0])
        if refined and refined[0][0] > candidates[0][0] + 1e-9:
            print(f"  [lookahead] refined top: {refined[0][4]} (was {candidates[0][4]})")
            candidates[:len(refined)] = refined
            # The refined winner also drives the returned placement. Keep the
            # drop-rest cells: execute_placement arms the lock-delay slide from
            # them, and dropping them silently killed in-window slides (the
            # piece fell past the trigger and the stale pending_slide then
            # blocked replanning of every piece after it).
            _, ri, offset, slide, placed, rest_cols, rest = candidates[0]
            best = {"offset": offset, "placed": placed, "score": candidates[0][0],
                    "rotations": ri, "slide": slide, "drop_cols": rest_cols,
                    "drop_rest": rest}

    print(f"  Top 5 placements:")
    for score, ri, offset, slide, placed, rest_cols, rest in candidates[:5]:
        cols = sorted(c for _, c in placed)
        col_str = f"{cols[0]}" if len(set(cols))==1 else f"{min(cols)}-{max(cols)}"
        slide_str = f" slide={slide:+d}" if slide else ""
        print(f"    col {col_str} rot {ri} score={score:.1f}{slide_str} at {[(r,c) for r,c in placed]}")

    return best


# === EXECUTION ===

# === HOTKEYS ===

# initial_cells / initial_set are declared in the INITIAL BOARD section above.
running = False
exiting = False
auto_mode = True  # F7 toggles: play automatically vs observation only
pending_slide = 0  # lock-delay slide requested for the piece that is landing now
slide_rest = None  # frozenset of cells where the piece is seen "touching" (slide trigger)
slide_placed = None  # frozenset of the planned final cells of the slide piece
soft_drop_down = False  # whether the DOWN key is currently HELD (soft drop)


def hold_soft_drop():
    """Hold the DOWN key. In this game ↓ only accelerates WHILE held, so a
    discrete press does nothing — the fall must keep the key pressed until the
    piece nears its rest position (or locks). Idempotent."""
    global soft_drop_down
    if not soft_drop_down:
        try:
            pyautogui.keyDown("down")
            soft_drop_down = True
        except Exception:
            pass


def release_soft_drop():
    """Release the DOWN key (if held). Must be called before steering a piece,
    firing a slide, or when the piece locks — otherwise the next piece would
    keep dropping at full speed. Idempotent."""
    global soft_drop_down
    if soft_drop_down:
        try:
            pyautogui.keyUp("down")
        except Exception:
            pass
        soft_drop_down = False


def piece_key(piece):
    """Stable identity of a falling piece: (orientation, columns, colors).
    Colors are included so a NEW domino with the same H(3,4) geometry as the
    previously placed one is not mistaken for the same piece (that bug made the
    bot just soft-drop it down the spawn column instead of placing it)."""
    cells = piece["cells"]
    ori = "H" if cells[0][0] == cells[1][0] else "V"
    cols = tuple(sorted(c for _, c in cells))
    colors = tuple(sorted(tuple((v // 30) * 30 for v in cl) for cl in piece["colors"]))
    return (ori, cols, colors)


def slide_should_fire(pr_cells, slide_rest, placed_cells=None, grid=None):
    """Whether a pending slide should fire now. The planner models the slide as
    happening AT the drop-rest rows (it shifts the rest cells sideways and
    re-drops them), so the slide must fire only in a small window there. Firing
    HIGHER is dangerous: the piece then FALLS in the slid column and can be
    caught by a block/init that sits above the drop-rest rows, locking the
    piece far too high. That is exactly what lost a live run: the slide fired
    at rows 2-4 and the piece locked at (5,0),(5,1) on an init at (6,0)
    instead of falling to (9,0),(9,1) as planned.
    With the grid + planned rest available, an extra guard is applied: the
    slid column must be clear BELOW the piece down to the planned rest. Without
    it, a slide fired in the window could still catch a mid-column ledge
    (e.g. an init) and lock a few rows above `placed` (M1 in the last live
    run: slide +2 fired at rows 6-7 and the piece locked at (6,1),(7,1) on the
    init at (8,1) instead of reaching (8,2),(9,2))."""
    pr_cols = set(c for _, c in pr_cells)
    sr_cols = set(c for _, c in slide_rest)
    if pr_cols != sr_cols:
        return False
    sr_top = min(r for r, _ in slide_rest)
    pr_top = min(r for r, _ in pr_cells)
    if not (sr_top - 2 <= pr_top <= sr_top + 1):
        return False
    if grid is None or placed_cells is None:
        return True
    s = sorted(c for _, c in placed_cells)[0] - sorted(c for _, c in slide_rest)[0]
    pr_top = min(r for r, _ in pr_cells)
    placed_bottom = max(r for r, _ in placed_cells)
    # The slid column must be clear from the piece's current top row down
    # THROUGH the planned rest cells, otherwise the slide is rejected (the piece
    # locks in the drop column — survivable but off-plan) or, worse, the piece
    # catches a mid-column ledge and locks far above `placed`. This is exactly
    # what made the winning run play "weird": M0's slide -2 and M1's slide +2
    # both fired with an init sitting at the piece's own rows in the slid
    # column and got half-rejected, leaving the pieces in columns the planner
    # never scored. The check extends to the PLACED rows themselves: the planner
    # re-drops the slide on a clean board (init erased), so an init sitting
    # exactly at the target cells is invisible to it and only this guard sees it.
    # The piece's OWN cells (already on the grid) are skipped — for a |s|<=2
    # slide the slid column overlaps the piece's current columns.
    own = set(pr_cells)
    for r in range(pr_top, placed_bottom + 1):
        for c in pr_cols:
            if (r, c + s) in own:
                continue
            if is_occupied(grid[r][c + s]):
                return False
    return True


# Real domino colors are bright (e.g. (187,116,0), (57,155,255), (148,175,0)).
# During a match-clear animation the board dims and read_grid hallucinates dark
# 'phantom' pieces like (0,0,90) or (24,21,101) that must NEVER be steered or
# planned — placing them wasted the move and produced score=-673 placements.
BRIGHT_MIN = 110


def _is_bright_piece(piece):
    """A genuine falling piece has at least one bright channel per cell."""
    return all(max(int(v) for v in cl) >= BRIGHT_MIN for cl in piece["colors"])


def _same_piece(cur, planned):
    """True if the detected piece is the planned one (same quantized colors).
    Guards the closed-loop steering in execute_placement against grabbing the
    NEXT spawn if the planned piece happened to lock mid-execution."""
    a = sorted(tuple((v // 30) * 30 for v in cl) for cl in cur["colors"])
    b = sorted(tuple((v // 30) * 30 for v in cl) for cl in planned["colors"])
    return a == b


def execute_placement(piece, placement):
    """Physically move the falling piece to the target placement with arrow keys,
    driven by LIVE detection so a lost key press (focus hiccup, game lag) or a
    stale starting snapshot cannot strand the piece:
      - rotate until the orientation matches the plan (verified each step)
      - move horizontally until the piece sits in the pre-slide column
      - for slide!=0, arm the lock-delay slide for the tracking loop to fire
    The piece falls to its rest position afterwards via the tracking loop.
    A rotation that fails once is retried; a column overrun is corrected."""
    global pending_slide, slide_rest, slide_placed
    slide = placement.get("slide", 0) or 0
    rest_cols = sorted(set(placement.get("drop_cols") or sorted(c for _, c in placement["placed"])))
    tgt_h = len(set(rest_cols)) > 1
    target_col = rest_cols[0]

    release_soft_drop()  # never steer with DOWN held
    restore_focus()

    reached = False
    t0 = time.time()
    refocused = False
    while time.time() - t0 < 2.5:
        img = capture_game_region()
        grid = read_grid(img)
        cur = find_falling_piece(grid)
        if cur is None:
            unsup = find_unsupported_cells(grid)
            if unsup:
                # still falling, just blurred crossing a row line — keep polling
                time.sleep(0.04)
                continue
            break  # locked / not visible
        if not _same_piece(cur, piece):
            break  # not our piece anymore (it locked; a new spawn appeared)
        cells = sorted(cur["cells"])
        if max(r for r, _ in cells) >= GRID_ROWS - 1:
            break  # too low to keep steering
        cur_h = cells[0][0] == cells[1][0]
        cur_cols = sorted(c for _, c in cells)
        if cur_h != tgt_h:
            press_key("up")
            time.sleep(0.05)
        elif cur_cols[0] < target_col:
            press_key("right")
            time.sleep(0.04)
        elif cur_cols[0] > target_col:
            press_key("left")
            time.sleep(0.04)
        else:
            reached = True
            break
        if not refocused and time.time() - t0 > 1.2:
            restore_focus()
            refocused = True

    if slide == 0:
        pending_slide = 0
        slide_rest = None
        slide_placed = None
    elif reached:
        pending_slide = slide
        slide_rest = frozenset(placement.get("drop_rest") or placement["placed"])
        slide_placed = frozenset(placement["placed"])
    else:
        # Could not verify the piece in the pre-slide column — do not risk a
        # blind lock-delay slide on a piece that may be elsewhere.
        pending_slide = 0
        slide_rest = None
        slide_placed = None

    print(f"  -> target cols {rest_cols} slide={slide:+d} reached={int(reached)}"
          f" -> placed {sorted(set(c for _, c in placement['placed']))}")


def hotkey_handler(e):
    global running, exiting, auto_mode, pending_slide, slide_rest, slide_placed, soft_drop_down
    if e.name == 'f8':
        exiting = True
        running = False
        pending_slide = 0
        slide_rest = None
        slide_placed = None
        release_soft_drop()
        print("\n[F8] Exiting...")
    elif e.name == 'f6' and not exiting:
        running = not running
        if running:
            print("\n[F6] Starting...")
            # Hide the console so it can't steal keyboard focus from the game.
            # Pattern from coin-match/flappy: wait_f6() minimizes on start.
            minimize_console()
        else:
            print("[F6] Stopped")
        pending_slide = 0
        slide_rest = None
        slide_placed = None
        release_soft_drop()
    elif e.name == 'f7' and not exiting:
        auto_mode = not auto_mode
        print(f"\n[F7] Automation {'ON' if auto_mode else 'OFF (observation only)'}")


# === MAIN ===

def main():
    global running, exiting, auto_mode, block_matcher, initial_cells, initial_set
    global pending_slide, slide_rest, slide_placed

    print("=== Roller Tetris ===")
    print(f"[F6] Start/Stop    [F7] Toggle automation (currently {'ON' if auto_mode else 'OFF'})    [F8] Exit")
    print(f"Saving block templates to: {BLOCKS_DIR}")
    print()

    ui_ocr.init()
    print(f"ui_ocr templates: {sorted(ui_ocr.STORE.templates)}")

    keyboard.on_press(hotkey_handler)

    initialized = False
    prev_occ_set = None
    stable_frames = 0
    next_block_id = 1
    tracking = False
    tracked_key = None
    move_counter = 0
    replay_step = 0

    while not exiting:
        if not running:
            time.sleep(0.1)
            initialized = False
            prev_occ_set = None
            stable_frames = 0
            tracking = False
            tracked_key = None
            release_soft_drop()
            continue

        if not initialized:
            print("Initializing...")
            find_game_origin()
            update_coords()
            ui_ocr.set_scale(SCALE)
            print(f"Game region: ({game_left},{game_top}) {game_w}x{game_h}")
            print(f"Screen origin: ({screen_origin_x}, {screen_origin_y}) scale={SCALE:.2f}")
            if SCALE < 0.9 or SCALE > 1.35:
                print(f"  WARNING: render scale {SCALE:.2f} is outside the reliable band "
                      f"0.9-1.35 (window much smaller/larger than 1920x1080). The timer/score "
                      f"font may be unreadable at this size; the bot will skip OCR rather than "
                      f"learn wrong glyphs.")

            # Wait until a FRESH game field is visible.
            # Start screen -> click Start -> countdown -> field.
            # After a level we also land here (Claim clicked -> back to Start).
            field_found = False
            stopped = False
            wait_started = None
            for attempt in range(120):
                screen = capture_full()
                end = _end_button_now(screen)
                if end is not None:
                    btn, label = end
                    if label == 'loss':
                        # A loss can happen while we wait for the field (e.g.
                        # the level runs while the bot polls for a fresh board).
                        # Click 'To games' and stop instead of clicking it as
                        # "Start" and looping forever on the game-over screen.
                        os.makedirs(BLOCKS_DIR, exist_ok=True)
                        cv2.imwrite(os.path.join(BLOCKS_DIR, "frame_gameover_init.png"), screen)
                        if wait_started is not None:
                            print(f"  elapsed since Start click: {time.time() - wait_started:.1f}s")
                        print(f"  GAME OVER during initialization — clicking 'To games' at ({btn[0]},{btn[1]}) and stopping")
                        pyautogui.click(btn[0], btn[1])
                        time.sleep(1)
                        print("\n=== GAME OVER — press F6 to retry ===")
                        running = False
                        stopped = True
                        break
                    # Still on an end screen ('win' or 'unknown'): click the
                    # button, don't just wait. Only a HIGH-CONFIDENCE 'loss'
                    # (real 'To games' match) stops the bot — see above.
                    print(f"  End screen still showing ({label}) — clicking at ({btn[0]},{btn[1]})...")
                    pyautogui.click(btn[0], btn[1])
                    time.sleep(1.5)
                    continue
                elif click_start():
                    print("  Clicked Start — polling for the field...")
                    wait_started = time.time()

                ref_img = capture_game_region()
                xs, ys = detect_grid(ref_img)
                if xs is None:
                    if attempt % 4 == 0:
                        print(f"  [init poll] no grid (attempt {attempt})")
                    time.sleep(0.2)
                    continue
                apply_detected_grid(xs, ys)
                grid_tmp = read_grid(ref_img)
                occ = sum(1 for row in grid_tmp for cell in row if is_occupied(cell))
                print(f"  [init poll] grid DETECTED, occ={occ} (attempt {attempt})")
                if occ > 30:
                    # end-of-level board, not a fresh field — keep waiting
                    time.sleep(0.2)
                    continue
                field_found = True
                break

            if not field_found:
                if stopped:
                    continue
                print("Could not find a fresh game field — retrying...")
                time.sleep(1)
                continue

            os.makedirs(BLOCKS_DIR, exist_ok=True)
            cv2.imwrite(os.path.join(BLOCKS_DIR, "debug_game_region.png"), ref_img)

            print(f"  Grid detected: x={[round(v) for v in xs]}")
            print(f"                 y={[round(v) for v in ys]}")

            # Learn initial board, excluding the first falling piece
            grid_before = read_grid(ref_img)
            piece = find_falling_piece(grid_before)
            exclude = set(piece["cells"]) if piece else set()
            if piece:
                print(f"  First piece at {piece['cells']} (excluded from initial)")
            learn_initial_board(ref_img, exclude_cells=exclude)

            # Save initial cell images
            for ic in initial_cells:
                r, c, color = ic["row"], ic["col"], ic["color"]
                cell_img = crop_cell(ref_img, r, c)
                fname = f"init_{r}_{c}.png"
                cv2.imwrite(os.path.join(BLOCKS_DIR, fname), cell_img)
                print(f"  Saved initial [{r},{c}]: {fname}  color={color}")
                next_block_id += 1

            initialized = True
            prev_occ_set = None
            stable_frames = 0
            tracking = False
            tracked_key = None
            ui_ocr.start_level()
            last_ui_log = (None, None)
            print("[ui] level started — learning timer/score templates")
            # A/B replay record: the initial board the level starts from, so an
            # offline script can re-decide moves with alternative scoring weights.
            print("[replay] init " + "/".join(
                f"{ic['row']},{ic['col']},{_hex(ic['color'])}" for ic in initial_cells))
            mode = "AUTOMATION" if auto_mode else "OBSERVATION"
            print(f"--- {mode} MODE — playing now ---")
            continue

        try:
            # End-of-level (win or loss): a wide cyan button appears at the
            # bottom of the field area and the board stops being played. The
            # button is found by its cyan mask, so this fires even when the
            # grid itself has already disappeared (win screen has no field).
            # One full-monitor grab per iteration: the end-button search and
            # the board read below both work off this frame.
            frame = capture_full()
            end = find_end_button(frame)
            if end is not None:
                btn, label = end
                cx, cy, w, h = btn
                print(f"  End of level ({label}) — clicking button at ({cx},{cy}) {w}x{h}")
                accepted = ui_ocr.finish_level()
                if accepted:
                    print(f"[ui] learned templates: {sorted(accepted)}")
                print(f"[ui] final score={ui_score} timer={ui_timer}")
                try:
                    os.makedirs(BLOCKS_DIR, exist_ok=True)
                    cv2.imwrite(os.path.join(BLOCKS_DIR, "frame_end_of_level.png"), capture_full())
                except Exception:
                    pass
                for _ in range(6):
                    pyautogui.click(cx, cy)
                    time.sleep(0.6)
                    if _end_button_now() is None:
                        break
                # ONE level per run: stop the bot. The user presses F6 to play
                # the next one (same flow as coin-match: after a round it
                # returns to wait_f6).
                if label == 'win':
                    print("\n=== LEVEL COMPLETE — press F6 for the next level ===")
                elif label == 'loss':
                    print("\n=== GAME OVER — level lost. Press F6 to retry ===")
                else:
                    print("\n=== LEVEL ENDED — press F6 for the next level ===")
                running = False
                initialized = False
                tracking = False
                tracked_key = None
                prev_occ_set = None
                release_soft_drop()
                continue

            # The game region is a sub-rect of the frame grabbed above — crop
            # it instead of a second MSS grab (halves per-frame capture cost).
            img = frame[game_top:game_top + game_h, game_left:game_left + game_w]
            grid = read_grid(img)

            # UI OCR: read score + timer each frame (feeds the template learner
            # so digits missing from ui_templates.json get learned from the
            # 00:59 -> 00:00 countdown). Log only on change.
            ui_score, ui_timer, _ = ui_ocr.observe(img)
            if (ui_score, ui_timer) != last_ui_log:
                print(f"[ui] score={ui_score} timer={ui_timer}")
                last_ui_log = (ui_score, ui_timer)

            # Initial cells that got matched/cleared must stop paying init
            # bonuses, or the planner keeps committing to already-finished
            # init columns (fake +120 on col 6 after that init was matched).
            reconcile_initial_cells(grid)

            # Stability: compare SET of occupied positions (ignore color shifts)
            occ_set = frozenset(
                (r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
                if is_occupied(grid[r][c])
            )
            if occ_set == prev_occ_set:
                stable_frames = min(stable_frames + 1, 5)
            else:
                stable_frames = 0
            prev_occ_set = occ_set
            is_stable = (stable_frames >= 2)

            piece = find_falling_piece(grid)
            if piece is not None and not _is_bright_piece(piece):
                # Dark 'piece' = a clear-animation phantom, not a real domino.
                # Pretend there is no piece so the loop neither steers it nor
                # plans a placement against the (garbage) mid-animation board.
                piece = None
            occ = len(occ_set)
            label = f"STABLE({stable_frames})" if is_stable else f"moving({stable_frames})"

            if auto_mode:
                if piece is not None:
                    key = piece_key(piece)
                    if pending_slide and slide_rest is not None:
                        pr_cells = piece["cells"]
                        # Fire the slide inside the drop-rest window (see
                        # slide_should_fire): the planner shifted the piece at
                        # exactly those rows, so a slide there lands at the
                        # re-simulated `placed`. DOWN must be released first — a
                        # held DOWN slams the piece into the lock before the
                        # presses land (pieces locked in the pre-slide column in
                        # the live runs). No restore_focus() here — a mouse click
                        # takes ~150ms while the piece is falling; the console
                        # is minimized anyway.
                        if slide_should_fire(pr_cells, slide_rest, slide_placed, grid):
                            release_soft_drop()  # the slide presses must not fight a held DOWN
                            s = pending_slide
                            n = abs(s)
                            for _ in range(n):
                                press_key("right" if s > 0 else "left")
                                time.sleep(0.02)
                            print(f"  <slide {s:+d}>")
                            pending_slide = 0
                            slide_rest = None
                            slide_placed = None
                            # Adopt the slid position so the tracker keeps
                            # accelerating the SAME piece instead of replanning.
                            slid_cells = [(r, c + s) for r, c in pr_cells]
                            tracked_key = piece_key({"cells": slid_cells, "colors": piece["colors"]})
                            # The slide just moved the piece sideways while `key`
                            # (computed above from the PRE-slide position) is stale.
                            # Skipping this frame's rest of the loop prevents the
                            # `top <= 2` new-spawn branch from replanning the same
                            # piece against the slide; next frame the piece is
                            # detected in the slid column and `key == tracked_key`.
                            continue
                    top = min(r for r, _ in piece["cells"])
                    if not tracking:
                        # Free: this is the piece to place.
                        _plan_and_execute = True
                    elif key == tracked_key:
                        # Same piece, still in its target column — accelerate the
                        # fall by HOLDING DOWN (a tap does nothing in this game).
                        # For a pending slide, let go ~5 rows above the rest
                        # position so the piece drifts through the drop-rest
                        # window at normal gravity and the tracking loop can
                        # fire the slide; a slide piece falling at soft-drop
                        # speed would blow straight past the window.
                        if pending_slide and slide_rest is not None:
                            pr_top = min(r for r, _ in piece["cells"])
                            sr_top = min(r for r, _ in slide_rest)
                            if pr_top <= sr_top - 5:
                                hold_soft_drop()
                            else:
                                release_soft_drop()
                        else:
                            hold_soft_drop()
                        _plan_and_execute = False
                    elif top <= 2:
                        # Genuinely new spawn: the piece we tracked locked and a
                        # fresh piece appeared in the spawn zone. (The key change
                        # alone is NOT enough — a column shift in detection of
                        # the SAME piece would otherwise cause a bogus replan.)
                        # Drop any slide that belonged to the piece that just
                        # locked — an un-fired slide blocked this branch, so the
                        # next pieces fell unsteered down the spawn column and
                        # stacked to the top (that is what lost the level).
                        pending_slide = 0
                        slide_rest = None
                        slide_placed = None
                        _plan_and_execute = True
                    else:
                        # Detection jitter of the tracked piece (column shift) —
                        # do nothing, keep waiting for it to lock. Don't hold DOWN
                        # here: the piece is not confirmed in its target column.
                        release_soft_drop()
                        _plan_and_execute = False
                    if _plan_and_execute:
                        print(f"\n  Piece {key} -> placing...")
                        pending_slide = 0
                        slide_rest = None
                        slide_placed = None
                        next_colors = detect_preview_colors(img)
                        placement = find_best_placement(grid, piece, next_colors)
                        if placement["placed"] is not None:
                            # A/B replay record: the observed board BEFORE the
                            # move, the current piece, the next-piece preview and
                            # the chosen move. An offline script feeds the same
                            # (board, piece, next) triple through a re-run of
                            # find_best_placement with different scoring weights
                            # and compares what each variant would have picked.
                            cols = "/".join(",".join(_hex(cell) for cell in row) for row in grid)
                            nc = ",".join(_hex(x) for x in next_colors) if next_colors else "None"
                            pc = ",".join(_hex(x) for x in piece["colors"])
                            pp = "".join(f"({r},{c})" for r, c in piece["cells"])
                            dc = sorted(set(placement.get("drop_cols") or []))
                            dcs = f"{dc[0]}" if len(dc) == 1 else f"{dc[0]}-{dc[1]}" if len(dc) == 2 else "?"
                            plc = "".join(f"({r},{c})" for r, c in placement["placed"])
                            print(f"[replay] step={replay_step} piece={pc} pcells={pp} next={nc} "
                                  f"drop={dcs} rot={placement['rotations']} "
                                  f"slide={placement['slide']:+d} placed={plc}")
                            print(f"[replay] grid {cols}")
                            replay_step += 1
                            execute_placement(piece, placement)
                            # Re-read the board right after the move and save a
                            # frame — diagnostics for phantom cells (occ was 8 in
                            # live runs when 6 was expected: 2 init + 2 placed +
                            # 2 new piece).
                            try:
                                after = capture_game_region()
                                g2 = read_grid(after)
                                occ2 = sum(1 for row in g2 for cell in row if is_occupied(cell))
                                fname = f"frame_move_{move_counter:03d}.png"
                                cv2.imwrite(os.path.join(BLOCKS_DIR, fname), after)
                                print(f"  [post-move] occ={occ2} saved {fname}")
                                move_counter += 1
                            except Exception:
                                pass
                        tracked_key = key
                        tracking = True
                        # The piece was just moved (columns changed), so its key
                        # no longer matches `key`. Adopt the key of the piece AT
                        # the drop columns so the tracker accelerates the same
                        # piece instead of replanning it at the top of the board.
                        if placement.get("placed") is not None:
                            rc = sorted(set(placement.get("drop_cols") or sorted(c for _, c in placement["placed"])))
                            if len(set(rc)) > 1:
                                exp_cells = [(0, rc[0]), (0, rc[1])]
                            else:
                                exp_cells = [(0, rc[0]), (1, rc[0])]
                            tracked_key = piece_key({"cells": exp_cells, "colors": piece["colors"]})
                else:
                    # The falling piece is momentarily NOT visible as a clean
                    # 2-cell component: it is blurred while crossing a row
                    # boundary, or its cells merged with the stack. This made
                    # tracking=False reset, so the next frame re-planned the SAME
                    # piece (visible frames 001/002, 003/004, ... showed identical
                    # placements with occ not growing). Keep tracking as long as
                    # SOMETHING is still falling; only reset once nothing is.
                    unsup = find_unsupported_cells(grid)
                    if tracking and pending_slide and slide_rest is not None and slide_placed is not None and unsup and set(unsup) <= set(slide_rest):
                        # The tracked piece has reached its drop-rest cells and the
                        # tracker no longer sees it as a falling piece (a rest
                        # domino whose one end floats over an empty cell is flagged
                        # unsupported, so this branch kept holding DOWN and slammed
                        # the piece into a lock before the slide could fire — that
                        # is why under-init slides -1 (pieces 9/13 in the live run)
                        # never moved and the init-1 4-match was never completed).
                        # It is now in the lock-delay window at the rest rows, where
                        # the planner's slide is legal: release DOWN and fire it.
                        if slide_should_fire(slide_rest, slide_rest, slide_placed, grid):
                            release_soft_drop()
                            s = pending_slide
                            n = abs(s)
                            for _ in range(n):
                                press_key("right" if s > 0 else "left")
                                time.sleep(0.02)
                            print(f"  <slide {s:+d} (rest)>")
                        pending_slide = 0
                        slide_rest = None
                        slide_placed = None
                    elif tracking and unsup:
                        # Same piece still in flight — do not lose it, accelerate.
                        hold_soft_drop()
                    elif unsup:
                        # Not tracked but something is falling (leftover half of a
                        # split domino / collapsing blocks): speed it up.
                        hold_soft_drop()
                    else:
                        # Nothing falling anymore — the piece landed. Drop the
                        # tracked identity so the NEXT piece is planned fresh.
                        release_soft_drop()
                        if pending_slide and slide_rest is not None and slide_placed is not None:
                            # Fallback: we never saw the piece at its rest cells
                            # (blurred while crossing the boundary). Try the
                            # slide anyway — but ONLY if the guard passes for the
                            # piece AT the rest cells. The fallback fires blind
                            # (the piece is not visible), so an unguarded press
                            # could shove the piece into a blocked slid column
                            # (init in the slide path) and half-lock it. If the
                            # guard fails, leave the piece in the drop column —
                            # survivable, off-plan. No restore_focus() here: a
                            # ~150ms mouse click just wastes the window; the game
                            # has the focus while the bot is placing pieces.
                            if slide_should_fire(slide_rest, slide_rest, slide_placed, grid):
                                release_soft_drop()
                                n = abs(pending_slide)
                                for _ in range(n):
                                    press_key("right" if pending_slide > 0 else "left")
                                    time.sleep(0.04)
                                print(f"  <slide {pending_slide:+d} (late)>")
                        pending_slide = 0
                        slide_rest = None
                        slide_placed = None
                        tracking = False
                        tracked_key = None
                cstr = " ".join(f"({b},{g},{r})" for b,g,r in piece["colors"]) if piece else ""
                pstr = " ".join(f"[{r},{c}]" for r,c in piece["cells"]) if piece else ""
                print(f"\r{label} occ={occ}  {pstr}  {cstr}                       ", end="")
                time.sleep(0.05)
            else:
                # Observation mode: report state, save new block types
                for ic in initial_cells:
                    r, c = ic["row"], ic["col"]
                    detected = tuple(grid[r][c])
                    expected = tuple(ic["color"])
                    if not color_similar(detected, expected):
                        d = max(abs(a - b) for a, b in zip(detected, expected))
                        print(f"\n  INIT[{r},{c}]: expected {expected} got {detected} DIFF(d={d})")

                if is_stable:
                    for r in range(GRID_ROWS):
                        for c in range(GRID_COLS):
                            color = grid[r][c]
                            if not is_occupied(color):
                                continue
                            cell_img = crop_cell(img, r, c)
                            matched_color, score = block_matcher.match(cell_img)
                            if matched_color is None:
                                block_matcher.register(cell_img, tuple(color), f"auto_{r}_{c}")
                                fname = f"block_{next_block_id}.png"
                                cv2.imwrite(os.path.join(BLOCKS_DIR, fname), cell_img)
                                print(f"\n  NEW block [{r},{c}]: {fname}  color={tuple(color)}")
                                next_block_id += 1

                if piece is not None:
                    cstr = " ".join(f"({b},{g},{r})" for b,g,r in piece["colors"])
                    pstr = " ".join(f"[{r},{c}]" for r,c in piece["cells"])
                    print(f"\r{label} occ={occ}  piece: {pstr}  colors: {cstr}        ", end="")
                else:
                    print(f"\r{label} occ={occ}  no piece                          ", end="")
                time.sleep(0.3)

        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(1)

    print(f"\nExited. {len(block_matcher.templates)} block types in {BLOCKS_DIR}")
    try:
        _LOG_STREAM.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
