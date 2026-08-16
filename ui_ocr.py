"""OCR for the score counter and countdown timer in the Roller Tetris UI.

The game renders both as small light-gray digits (~7x9 px) on a dark panel.
The font is fixed, so recognition is template matching rather than a general
OCR engine. Templates are built automatically: the level timer counts down
00:59 -> 00:00 and the (known) countdown trajectory labels each glyph slot,
so after one full level all ten digits 0-9 plus ':' are learned with no
manual calibration. Templates persist to ui_templates.json and are seeded
from Blocks/scores.png when that calibration frame is present.

Coordinate note: all crops are in game-region coordinates (0,0 = the
game_region capture), i.e. the same space as tetris_automation's `img`.
Verified against Blocks/frame_move_*.png:
  * score digits are centered at x~766 and grow outward;
  * the timer is a fixed-width mm:ss with the colon at x=764..766.
"""

import base64
import json
import os

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_PATH = os.path.join(SCRIPT_DIR, "ui_templates.json")
SEED_PATH = os.path.join(SCRIPT_DIR, "Blocks", "scores.png")

# Crop rectangles in game-region coordinates as (y0, y1, x0, x1).
SCORE_CROP = (212, 239, 706, 824)
TIMER_CROP = (262, 282, 740, 792)

# Fixed glyph-cell x-centers of the timer (m1, m2, ':', s1, s2).
TIMER_CELL_X = (749, 757, 765, 774, 782)

# Digit pixels sit in roughly [100, 220] gray: the panel is ~43, and the
# brighter calibration white frames / box borders fall outside this band.
GLYPH_LO, GLYPH_HI = 100, 215
MATCH_THRESHOLD = 0.7

# Render scale of the game relative to the 1920x1080 reference (set via
# set_scale()). All crops/positions above are scaled to the render scale;
# glyph patches are matched at their native resolution (match_patch downscales
# the larger of two patches), so templates stay resolution-independent.
SCALE = 1.0


def _scaled(v):
    return int(round(v * SCALE))


def _scaled_rect(rect):
    return tuple(_scaled(v) for v in rect)


def _scaled_cell_x():
    return tuple(_scaled(v) for v in TIMER_CELL_X)


def set_scale(s):
    """Configure the game render scale (1.0 = reference 1920x1080)."""
    global SCALE
    SCALE = float(s) if s and s > 0 else 1.0


def _downscale(patch, shape):
    """Downscale a patch to shape (never upscales); returns bool array.
    Uses bilinear (INTER_LINEAR), the same filter browsers use when scaling a
    window, so scaled renders match templates downscaled the same way."""
    return cv2.resize(patch.astype(np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_LINEAR) > 0.5


# === glyph extraction =======================================================

def _to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _mask(crop_gray):
    return (crop_gray >= GLYPH_LO) & (crop_gray <= GLYPH_HI)


def extract_glyphs(gray, y0, y1, x0, x1, min_area=4):
    """Split the bright marks inside a crop into glyph patches.

    Returns a list of dicts with keys 'x','y','w','h' (game-region coords)
    and 'patch' (a bool ndarray). The two dots of the timer colon are merged
    into a single glyph because they overlap in x with a tiny vertical gap.
    """
    m = _mask(gray[y0:y1, x0:x1]).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for i in range(1, n):
        cx, cy, w, h, a = stats[i]
        if a < min_area:
            continue
        comps.append((cx, cy, w, h))
    comps.sort(key=lambda c: (c[0], c[1]))
    merged = []
    for cx, cy, w, h in comps:
        if merged:
            lx, ly, lw, lh = merged[-1]
            x_overlap = cx < lx + lw and lx < cx + w
            vgap = cy - (ly + lh)
            if x_overlap and vgap <= _scaled(3):
                nx, ny = min(lx, cx), min(ly, cy)
                nr, nb = max(lx + lw, cx + w), max(ly + lh, cy + h)
                merged[-1] = (nx, ny, nr - nx, nb - ny)
                continue
        merged.append((cx, cy, w, h))
    glyphs = []
    for cx, cy, w, h in merged:
        glyphs.append({
            "x": cx + x0, "y": cy + y0, "w": w, "h": h,
            "patch": m[cy:cy + h, cx:cx + w].astype(bool),
        })
    return glyphs


# === template matching ======================================================

def _iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def match_patch(patch, template, shift=1):
    """Best IoU between two glyph patches over small relative shifts.

    Patches may have different resolutions (e.g. a 0.8x render vs a 1:1
    template): the larger patch is downscaled to the smaller one's size so
    comparison happens at the observed native resolution."""
    a, b = patch, template
    if a.size > b.size:
        a = _downscale(a, b.shape)
    elif b.size > a.size:
        b = _downscale(b, a.shape)
    best = 0.0
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            aa = np.zeros((a.shape[0] + 2, a.shape[1] + 2), dtype=bool)
            aa[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]] = a
            bb = np.zeros((b.shape[0] + 2, b.shape[1] + 2), dtype=bool)
            bb[1:1 + b.shape[0], 1:1 + b.shape[1]] = b
            h = min(aa.shape[0], bb.shape[0])
            w = min(aa.shape[1], bb.shape[1])
            best = max(best, _iou(aa[:h, :w], bb[:h, :w]))
    return best


class GlyphStore:
    """label -> bool patch; matches by best-over-shift IoU."""

    def __init__(self, path=TEMPLATES_PATH):
        self.templates = {}
        self.path = path

    def add(self, label, patch):
        if label not in self.templates:
            self.templates[label] = patch.astype(bool)

    def has(self, label):
        return label in self.templates

    def match(self, patch):
        best_label, best_score = None, 0.0
        for label, tpl in self.templates.items():
            s = match_patch(patch, tpl)
            if s > best_score:
                best_label, best_score = label, s
        return best_label if best_label is not None and best_score >= MATCH_THRESHOLD else None

    def save(self, path=None):
        path = path or self.path
        data = {}
        for label, patch in self.templates.items():
            ok, buf = cv2.imencode(".png", (patch.astype(np.uint8) * 255))
            if ok:
                data[label] = base64.b64encode(buf.tobytes()).decode("ascii")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except OSError:
            pass

    def load(self, path=None):
        path = path or self.path
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        for label, b64 in data.items():
            try:
                buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            except Exception:
                continue
            if img is not None:
                self.templates[label] = img > 127


# === OCR ====================================================================

def ocr_score(img, store):
    gray = _to_gray(img)
    glyphs = extract_glyphs(gray, *_scaled_rect(SCORE_CROP))
    if not glyphs:
        return None
    out = []
    for g in glyphs:
        d = store.match(g["patch"])
        if d is None:
            return None
        out.append(d)
    return "".join(out)


def ocr_timer(img, store):
    gray = _to_gray(img)
    glyphs = extract_glyphs(gray, *_scaled_rect(TIMER_CROP))
    if len(glyphs) < 4:
        return None
    classified = []
    for g in glyphs:
        d = store.match(g["patch"])
        if d is None:
            return None
        classified.append((g["x"], d))
    classified.sort()
    vals = [d for _, d in classified]
    if ":" in vals:
        i = vals.index(":")
        if i == 2 and len(vals) == 5:
            vals = vals[:2] + vals[3:]
        else:
            return None
    if len(vals) != 4:
        return None
    if not all(c.isdigit() for c in vals):
        return None
    return "{}{}:{}{}".format(*vals)


def timer_to_seconds(mmss):
    """'00:59' -> 59. None on anything unparseable."""
    if not mmss or ":" not in mmss:
        return None
    mm, ss = mmss.split(":")
    if not mm.isdigit() or not ss.isdigit():
        return None
    return int(mm) * 60 + int(ss)


# === auto-learning from the countdown timer =================================

def _dominant_rep(patches):
    """Find the dominant glyph shape in a patch list, or None if split."""
    reps = []  # (rep_patch, count)
    for p in patches:
        best_i, best_s = None, 0.0
        for i, (rep, _) in enumerate(reps):
            s = match_patch(p, rep)
            if s > best_s:
                best_s, best_i = s, i
        if best_i is not None and best_s >= MATCH_THRESHOLD:
            reps[best_i][1] += 1
        else:
            reps.append([p.astype(bool), 1])
    reps.sort(key=lambda r: r[1], reverse=True)
    if reps and reps[0][1] >= 2 and reps[0][1] >= 0.6 * len(patches):
        return reps[0][0]
    return None


class TimerLearner:
    """Collects timer glyph slots each frame and labels them from the
    known 00:59 -> 00:00 countdown trajectory at finish_level()."""

    def __init__(self, store):
        self.store = store
        self.t0 = None
        self.samples = []  # (wall_time, {slot: patch})

    def start_level(self, wall_time=None):
        self.t0 = wall_time if wall_time is not None else __import__("time").time()
        self.samples = []

    def feed(self, img, wall_time=None):
        if self.t0 is None:
            return
        import time as _t
        now = wall_time if wall_time is not None else _t.time()
        gray = _to_gray(img)
        slots = {}
        cell_x = _scaled_cell_x()
        for g in extract_glyphs(gray, *_scaled_rect(TIMER_CROP)):
            cx = g["x"] + g["w"] // 2
            d, dist = min(((i, abs(cell_x[i] - cx)) for i in range(5)),
                          key=lambda t: t[1])
            if dist <= _scaled(7):
                slots[d] = g["patch"]
        if slots:
            self.samples.append((now, slots))

    def solve(self):
        if self.t0 is None or not self.samples:
            return {}
        # The timer value is constant inside each whole second, so collapse the
        # raw samples by (wall-second, slot) and keep the dominant glyph. This
        # isolates the sub-second capture offset: only the single boundary
        # window (if any) can vote wrong, not every boundary frame.
        buckets = {}
        for wall, slots in self.samples:
            b = int(round(wall - self.t0))
            d = buckets.setdefault(b, {})
            for slot, patch in slots.items():
                d.setdefault(slot, []).append(patch)
        votes = {}
        for b, slots in buckets.items():
            v = {}
            for slot, patches in slots.items():
                rep = _dominant_rep(patches)
                if rep is not None:
                    v[slot] = rep
            if v:
                votes[b] = v
        # The level always starts at 00:59, so the first whole-second window
        # must map to 59 (a value of 60 clamps to the same display). This
        # locks the sub-second phase so short levels cannot drift, where
        # consecutive digits collapse into internally-consistent wrong classes.
        best = (None, ())
        for delta in [d / 100.0 for d in range(-100, 101, 5)]:
            if min(59, 59 - round(0 - delta)) not in (59, 60):
                continue
            classes = {}
            for b, slots in votes.items():
                T = min(59, 59 - round(b - delta))
                if T < 0:
                    continue
                mm, ss = divmod(T, 60)
                expected = {0: str(mm // 10), 1: str(mm % 10), 2: ":",
                            3: str(ss // 10), 4: str(ss % 10)}
                for slot, label in expected.items():
                    patch = slots.get(slot)
                    if patch is not None:
                        classes.setdefault(label, []).append(patch)
            accepted = {}
            support = {}
            for label, patches in classes.items():
                rep = _dominant_rep(patches)
                if rep is not None:
                    accepted[label] = rep
                    support[label] = len(patches)
            collides = False
            labels = list(accepted)
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    if match_patch(accepted[labels[i]], accepted[labels[j]]) >= 0.9:
                        collides = True
                        break
                if collides:
                    break
            if collides:
                continue
            conflicts = self._conflicts(accepted)
            total = sum(support.values())
            key = (len(accepted), -conflicts, total, -abs(delta))
            if best[0] is None or key > best[0]:
                best = (key, accepted)
        accepted = best[1]
        if best[0] is None:
            return {}
        for label, patch in accepted.items():
            self.store.add(label, patch)
        self.store.save()
        return accepted

    def _conflicts(self, accepted):
        """Count accepted labels that contradict an existing template."""
        conflicts = 0
        for label, patch in accepted.items():
            own = match_patch(patch, self.store.templates[label]) if label in self.store.templates else None
            for other, tpl in self.store.templates.items():
                if other == label:
                    continue
                s_other = match_patch(patch, tpl)
                if s_other >= MATCH_THRESHOLD and (own is None or s_other > own + 0.05):
                    conflicts += 1
        return conflicts


# === module facade ==========================================================

STORE = GlyphStore()
LEARNER = TimerLearner(STORE)


def _seed_from_scores_png():
    """Seed templates 0,5,9,':' from the calibration frame (if present)."""
    if not os.path.exists(SEED_PATH):
        return
    img = cv2.imread(SEED_PATH)
    if img is None:
        return
    gray = _to_gray(img)
    cell_x = _scaled_cell_x()
    for g in extract_glyphs(gray, *_scaled_rect(TIMER_CROP)):
        cx = g["x"] + g["w"] // 2
        d, dist = min(((i, abs(cell_x[i] - cx)) for i in range(5)),
                      key=lambda t: t[1])
        if dist <= _scaled(7):
            STORE.add({0: "0", 1: "0", 2: ":", 3: "5", 4: "9"}[d], g["patch"])
    for g in extract_glyphs(gray, *_scaled_rect(SCORE_CROP)):
        STORE.add("0", g["patch"])


def init():
    STORE.load()
    _seed_from_scores_png()
    if STORE.templates:
        STORE.save()
    return STORE


def observe(img):
    """OCR score + timer on a game-region frame and feed the learner."""
    try:
        LEARNER.feed(img)
        score = ocr_score(img, STORE)
        timer = ocr_timer(img, STORE)
        return score, timer, timer_to_seconds(timer)
    except Exception:
        return None, None, None


def start_level():
    LEARNER.start_level()


def finish_level():
    return LEARNER.solve()


if __name__ == "__main__":
    init()
    print("templates:", sorted(STORE.templates))
    for fn in sorted(os.listdir(os.path.join(SCRIPT_DIR, "Blocks"))):
        if not fn.startswith("frame_move_"):
            continue
        img = cv2.imread(os.path.join(SCRIPT_DIR, "Blocks", fn))
        if img is None:
            continue
        s, t, _ = observe(img)
        print(f"{fn}: score={s} timer={t}")
