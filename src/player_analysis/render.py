"""Broadcast-style video of tracking, possession, passes and turnovers.

    player-analysis render --source clip.mp4 --dir out/clip \
        --names "GREEN,RED" --colors "#7DFF6B,#FF4B4B"

Reads tracking_clean.csv, possession.csv and events.csv from --dir (written by
`events`) and writes events.mp4 there.
"""

import argparse
import math
import os
import subprocess

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from PIL import Image, ImageDraw, ImageFont
from sports.configs.soccer import SoccerPitchConfiguration
from tqdm import tqdm

from . import options

CONFIG = SoccerPitchConfiguration()
FONT_DIR = "/System/Library/Fonts/Supplemental/"
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
PANEL = (28, 20, 16)        # BGR, near-black navy
MUTED = (190, 175, 165)
PASS_C = (255, 225, 70)     # electric cyan
TURN_C = (70, 70, 255)      # red
GOLD = (40, 200, 255)
GOOD = (120, 230, 90)
GREY = (205, 205, 205)
REF_C = (120, 220, 255)     # pale amber
LINGER_S = 1.6
TRAIL_S = 0.7


def bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))


def font(name: str, size: int):
    try:
        return ImageFont.truetype(FONT_DIR + name, size)
    except OSError:
        return ImageFont.load_default()


class Texts:
    """Collect text during drawing, render once per frame with real fonts."""

    def __init__(self, scale: float):
        self.items = []
        s = lambda n: max(8, int(n * scale))  # noqa: E731
        self.f = {
            "tag": font("DIN Alternate Bold.ttf", s(17)),
            "small": font("DIN Alternate Bold.ttf", s(20)),
            "body": font("DIN Alternate Bold.ttf", s(26)),
            "head": font("DIN Condensed Bold.ttf", s(34)),
            "big": font("DIN Condensed Bold.ttf", s(46)),
        }

    def add(self, xy, s, f="body", color=WHITE, anchor="la", stroke=0):
        self.items.append((xy, str(s), self.f[f], color, anchor, stroke))

    def width(self, s, f="body") -> int:
        return int(self.f[f].getlength(str(s)))

    def flush(self, frame: np.ndarray) -> np.ndarray:
        img = Image.fromarray(frame)  # BGR treated as RGB; colours are BGR too
        d = ImageDraw.Draw(img)
        for xy, s, f, color, anchor, stroke in self.items:
            d.text(xy, s, font=f, fill=color, anchor=anchor,
                   stroke_width=stroke, stroke_fill=BLACK)
        self.items = []
        return np.array(img)


def panel(img, p0, p1, radius, color=PANEL, alpha=0.78):
    """Translucent rounded rectangle."""
    h, w = img.shape[:2]
    x0, y0 = max(0, p0[0]), max(0, p0[1])
    x1, y1 = min(w, p1[0]), min(h, p1[1])
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = roi.copy()
    rh, rw = roi.shape[:2]
    r = min(radius, rh // 2, rw // 2)
    cv2.rectangle(ov, (r, 0), (rw - r, rh), color, -1)
    cv2.rectangle(ov, (0, r), (rw, rh - r), color, -1)
    for c in ((r, r), (rw - r - 1, r), (r, rh - r - 1), (rw - r - 1, rh - r - 1)):
        cv2.circle(ov, c, r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, roi, 1 - alpha, 0, roi)


def arc(a, b, lift=0.2, n=48) -> np.ndarray:
    """Curved path from a to b, bulging upwards on screen."""
    a, b = np.array(a, float), np.array(b, float)
    c = (a + b) / 2 - np.array([0, lift * np.linalg.norm(b - a)])
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b).astype(np.int32)


def arrow_head(img, pts, color, size):
    if len(pts) < 3:
        return
    tip, back = pts[-1].astype(float), pts[max(0, len(pts) - 4)].astype(float)
    d = tip - back
    n = np.linalg.norm(d)
    if n < 1:
        return
    d /= n
    side = np.array([-d[1], d[0]])
    tri = np.array([tip + d * size * 0.6, tip - d * size + side * size * 0.6,
                    tip - d * size - side * size * 0.6], np.int32)
    cv2.fillPoly(img, [tri], color, cv2.LINE_AA)


class MiniMap:
    """Dark tactical pitch in the corner."""

    def __init__(self, width: int):
        self.pad = int(width * 0.04)
        self.k = (width - 2 * self.pad) / CONFIG.length  # px per cm
        self.w = width
        self.h = int(CONFIG.width * self.k) + 2 * self.pad
        base = np.full((self.h, self.w, 3), (34, 26, 20), np.uint8)
        stripes = 12
        for i in range(stripes):  # mowing stripes
            x0 = self.pad + int(i * CONFIG.length * self.k / stripes)
            x1 = self.pad + int((i + 1) * CONFIG.length * self.k / stripes)
            shade = (58, 74, 40) if i % 2 else (52, 66, 36)
            cv2.rectangle(base, (x0, self.pad), (x1, self.h - self.pad), shade, -1)
        line = (215, 225, 215)
        v = CONFIG.vertices
        for a, b in CONFIG.edges:
            cv2.line(base, self.cm(v[a - 1]), self.cm(v[b - 1]), line, 1, cv2.LINE_AA)
        centre = (CONFIG.length / 2, CONFIG.width / 2)
        cv2.circle(base, self.cm(centre), int(CONFIG.centre_circle_radius * self.k),
                   line, 1, cv2.LINE_AA)
        for x in (CONFIG.penalty_spot_distance,
                  CONFIG.length - CONFIG.penalty_spot_distance):
            cv2.circle(base, self.cm((x, CONFIG.width / 2)), 2, line, -1, cv2.LINE_AA)
        self.base = base
        m = np.zeros((self.h, self.w), np.float32)
        panel_mask = np.zeros((self.h, self.w, 3), np.uint8)
        panel(panel_mask, (0, 0), (self.w, self.h), 16, WHITE, 1.0)
        m[:] = panel_mask[..., 0] / 255.0
        self.mask = (m * 0.92)[..., None]

    def cm(self, p):
        return (self.pad + int(p[0] * self.k), self.pad + int(p[1] * self.k))

    scale = (100.0, 100.0)

    def m(self, x_m, y_m):
        return self.cm((x_m * self.scale[0], y_m * self.scale[1]))

    def paste(self, frame, img, x, y):
        roi = frame[y:y + self.h, x:x + self.w]
        roi[:] = (roi * (1 - self.mask) + img * self.mask).astype(np.uint8)


def dim(img):
    return cv2.convertScaleAbs(img, alpha=0.6)


def ring(img, p, k, color, px, thick=4):
    cv2.ellipse(img, p, (px(32 * k), px(12 * k)), 0, 0, 360, color, px(thick), cv2.LINE_AA)


def option_label(img, texts, p, k, l1, l2, color, px):
    W = img.shape[1]
    tw = max(texts.width(l1, "small"), texts.width(l2, "tag")) + px(24)
    cx = int(np.clip(p[0], tw // 2 + px(8), W - tw // 2 - px(8)))
    top = max(px(8), p[1] - px(92 * k) - px(52))
    panel(img, (cx - tw // 2, top), (cx + tw // 2, top + px(52)), px(10), PANEL, 0.9)
    cv2.rectangle(img, (cx - tw // 2, top + px(10)), (cx - tw // 2 + px(4), top + px(42)),
                  color, -1)
    texts.add((cx, top + px(16)), l1, "small", color, "mm")
    texts.add((cx, top + px(38)), l2, "tag", WHITE, "mm")


def caption(img, texts, kicker, title, sub, color, px):
    H, W = img.shape[:2]
    tw = max(texts.width(title, "big"), texts.width(sub, "body")) + px(80)
    cx, y0 = W // 2 + px(120), H - px(170)
    panel(img, (cx - tw // 2, y0), (cx + tw // 2, y0 + px(124)), px(18), PANEL, 0.92)
    cv2.rectangle(img, (cx - tw // 2, y0 + px(18)), (cx - tw // 2 + px(6), y0 + px(106)),
                  color, -1)
    texts.add((cx, y0 + px(14)), kicker, "tag", MUTED, "ma")
    texts.add((cx, y0 + px(58)), title, "big", color, "mm")
    texts.add((cx, y0 + px(98)), sub, "body", WHITE, "mm")


def recommend_reason(best, shown) -> str:
    others = shown[shown.to_id != best.to_id]
    if best.kind == "shot":
        return "in range with a clear sight of goal"
    if best.kind == "carry":
        return "space in front and no pass is better"
    if best.beats >= 2:
        return f"it takes {best.beats} defenders out of the game"
    if others.empty:
        return "the only open option"
    safest = best.safe >= others.safe.max()
    most = best.threat >= others.threat.max()
    if safest and most:
        return "the safest and the most dangerous option"
    if most:
        return "the most dangerous option that is still open"
    if safest:
        return "the safest option"
    return "the best balance of safety and threat"


def pause_frames(base, texts, e, opts, snap, pos, sizes, team_c, px, fps, to_px):
    """Frames shown while play is paused before a pass: the options appear,
    each one is played out (ball against the nearest defender), then the
    recommendation."""
    legal = opts[~opts["offside"]]
    best = legal.iloc[0]
    rest = legal.iloc[1:]
    shown = pd.concat([legal.iloc[:1],
                       rest[rest["safe"] >= options.MIN_SAFE_SHOWN].head(2)])
    if e.from_id not in pos:
        return
    H_img = base.shape[0]

    def target_px(o):
        rid = int(o.to_id)
        if o.kind == "feet" or to_px is None:
            return pos.get(rid)
        if rid >= 0 and rid not in pos:
            return None
        return to_px((o.tx, o.ty))

    tp = {int(o.to_id): target_px(o) for o in shown.itertuples()}
    shown = shown[[tp[int(i)] is not None for i in shown.to_id]]
    if shown.empty:
        return
    a = pos[e.from_id]
    arcs = {int(o.to_id): arc(a, tp[int(o.to_id)], lift=0.16, n=80)
            for o in shown.itertuples()}
    size_at = {k: sizes.get(k, 0.55 + 0.75 * min(max(p[1], 0), H_img) / H_img)
               if shown[shown.to_id == k].kind.iloc[0] == "feet"
               else 0.55 + 0.75 * min(max(p[1], 0), H_img) / H_img
               for k, p in tp.items() if p is not None}

    def stats(o):
        extra = f"   beats {o.beats}" if o.beats >= 2 else ""
        return f"safety {o.safe * 100:.0f}   threat {o.threat * 100:.0f}{extra}"
    opp_c = team_c[1 - e.team]

    def scene(focus=None, prog=1.0, labels=True, pulse=0.0):
        img = dim(base)
        ring(img, a, sizes[e.from_id], WHITE, px)
        for o in reversed(list(shown.itertuples())):
            rid = int(o.to_id)
            is_best = rid == int(best.to_id)
            col = GOLD if is_best else WHITE
            faded = focus is not None and rid != focus
            if faded:
                col = (110, 110, 110)
            pts = arcs[rid][:max(2, int(len(arcs[rid]) * prog))]
            thick = 2 if faded else 5 + int(2 * pulse) if is_best else 3
            cv2.polylines(img, [pts], False, col, px(thick), cv2.LINE_AA)
            arrow_head(img, pts, col, px(15 if is_best and not faded else 11))
            ring(img, tp[rid], size_at[rid], col, px, 2 if faded else 4)
            if o.kind == "space" and rid in pos:  # the run onto the ball
                cv2.line(img, pos[rid], tp[rid], col, px(2), cv2.LINE_AA)
                ring(img, pos[rid], sizes[rid], col, px, 2)
            if labels and not faded:
                option_label(img, texts, tp[rid], size_at[rid], options.title(o),
                             stats(o), col, px)
        return img

    # 1. the options appear
    n0 = int(0.9 * fps)
    for j in range(n0):
        img = scene(prog=min(1.0, (j + 1) / (0.5 * fps)))
        caption(img, texts, "DECISION POINT", f"#{e.from_id} ON THE BALL",
                f"{len(shown)} good option{'s' if len(shown) != 1 else ''} "
                f"out of {len(opts)} considered", WHITE, px)
        yield texts.flush(img)

    # 2. play each option out, best last
    n1, run = int(1.9 * fps), int(1.3 * fps)
    order = list(shown.itertuples())[::-1]
    for n_, o in enumerate(order):
        rid = int(o.to_id)
        is_best = rid == int(best.to_id)
        col = GOLD if is_best else WHITE
        cut = o.t_def_crit < o.t_ball_crit  # defender gets to the path first
        has_def = o.crit_def in pos
        total = max(o.t_ball, o.t_def_crit if has_def and cut else 0.0, 0.3)
        hit = arcs[rid][int(o.crit_frac * (len(arcs[rid]) - 1))]
        for j in range(n1):
            t = min(1.0, j / run) * total
            img = scene(focus=rid, labels=False)
            frac = min(1.0, t / max(o.t_ball, 1e-3))
            if cut and has_def:
                frac = min(frac, o.crit_frac)
            # everyone else keeps running the way they were going
            if to_px is not None:
                for tid, s in snap.iterrows():
                    if tid in (e.from_id, o.crit_def) or tid not in pos:
                        continue
                    if tid == rid and o.kind == "space":  # he sprints onto it
                        g0 = np.array(pos[rid], float)
                        g = tuple((g0 + (np.array(tp[rid]) - g0)
                                   * min(1.0, t / max(o.t_ball, 1e-3))).astype(int))
                        cv2.circle(img, g, px(9), col, px(3), cv2.LINE_AA)
                        continue
                    if tid == rid:
                        continue
                    g = to_px((s.x_m + s.vx * t, s.y_m + s.vy * t))
                    if g is None or np.hypot(g[0] - pos[tid][0], g[1] - pos[tid][1]) < px(6):
                        continue
                    c = team_c[int(s.team)]
                    cv2.line(img, pos[tid], g, c, px(1), cv2.LINE_AA)
                    cv2.circle(img, g, px(7), c, px(2), cv2.LINE_AA)
            if has_def:
                d0 = np.array(pos[o.crit_def], float)
                go = float(np.clip((t - options.REACTION_S)
                                   / max(o.t_def_crit - options.REACTION_S, 0.05), 0, 1))
                g = tuple((d0 + (hit - d0) * go).astype(int))
                cv2.line(img, pos[o.crit_def], g, opp_c, px(2), cv2.LINE_AA)
                ring(img, pos[o.crit_def], sizes[o.crit_def], opp_c, px, 2)
                cv2.circle(img, g, px(13), opp_c, px(3), cv2.LINE_AA)
                cv2.circle(img, g, px(4), opp_c, -1, cv2.LINE_AA)
            bp = arcs[rid][int(frac * (len(arcs[rid]) - 1))]
            cv2.circle(img, tuple(int(v) for v in bp), px(11), WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in bp), px(11), BLACK, px(2), cv2.LINE_AA)
            done = j >= run
            if done and cut and has_def:
                h = tuple(int(v) for v in hit)
                for dx, dy in ((1, 1), (1, -1)):
                    cv2.line(img, (h[0] - px(16) * dx, h[1] - px(16) * dy),
                             (h[0] + px(16) * dx, h[1] + px(16) * dy), TURN_C, px(5),
                             cv2.LINE_AA)
            state = ("OPEN" if o.safe >= 0.6 else "TIGHT" if o.safe >= 0.35 else "RISKY")
            scol = GOOD if state == "OPEN" else GOLD if state == "TIGHT" else TURN_C
            timing = (f"ball needs {o.t_ball_crit:.1f} s to pass the nearest defender, "
                      f"he needs {o.t_def_crit:.1f} s" if has_def
                      else f"ball arrives in {o.t_ball:.1f} s, no defender near the path")
            option_label(img, texts, tp[rid], size_at[rid],
                         f"{options.title(o)}  {state}", stats(o), scol, px)
            caption(img, texts, f"OPTION {n_ + 1} OF {len(order)}",
                    options.title(o), timing, col, px)
            yield texts.flush(img)

    # 3. the recommendation
    n2 = int(1.4 * fps)
    for j in range(n2):
        pulse = 0.5 + 0.5 * math.sin(j / fps * 2 * math.pi * 1.6)
        img = scene(pulse=pulse)
        caption(img, texts, "RECOMMENDED", options.title(best),
                recommend_reason(best, shown).capitalize()
                + f"  (safety {best.safe * 100:.0f}, threat {best.threat * 100:.0f})",
                GOLD, px)
        yield texts.flush(img)


def verdict_text(e, opts):
    """What to say once we have seen what the player did."""
    legal = opts[~opts["offside"]]
    best = legal.iloc[0]
    if e.type != "pass":
        return ("BALL LOST", TURN_C,
                f"#{e.from_id} lost it.  Recommended: {options.title(best).lower()}")
    c = opts[opts.to_id == e.to_id]
    c = c.iloc[0] if len(c) else best
    verdict = options.judge(opts, e.to_id)
    why = ("safer and more dangerous" if best.safe > c.safe and best.threat > c.threat
           else "more dangerous" if best.threat > c.threat else "safer")
    if verdict == "best choice":
        return ("BEST OPTION CHOSEN", GOOD,
                f"#{e.from_id} played #{e.to_id}, the recommended pass")
    if verdict == "good choice":
        return ("GOOD DECISION", GOOD, f"#{e.from_id} played #{e.to_id}.  "
                f"{options.title(best).capitalize()} was also on: {why}")
    return ("BETTER OPTION AVAILABLE", GOLD, f"#{e.from_id} played #{e.to_id}.  "
            f"{options.title(best).capitalize()} was {why}")


def render(source: str, d: str, names, colors) -> str:
    track = pd.read_csv(os.path.join(d, "tracking_clean.csv"))
    poss = pd.read_csv(os.path.join(d, "possession.csv"))
    ev = pd.read_csv(os.path.join(d, "events.csv"))
    ev = ev[ev["type"] != "restart"].reset_index(drop=True)
    info = sv.VideoInfo.from_video_path(source)
    fps, W, H = info.fps, info.width, info.height
    S = H / 1080
    px = lambda n: max(1, int(round(n * S)))  # noqa: E731
    n = int(track["frame"].max()) + 1
    linger, trail_n = int(LINGER_S * fps), int(TRAIL_S * fps)
    team_c = {0: colors[0], 1: colors[1], -1: REF_C}
    by_frame = dict(tuple(track.groupby("frame")))

    holder = np.full(n, -1)
    control = np.zeros((n, 2))
    for p in poss.itertuples():
        holder[p.start_frame:p.end_frame + 1] = p.track_id
        control[p.start_frame:p.end_frame + 1, p.team] = 1
    control = control.cumsum(axis=0)
    k_back = max(1, int(0.2 * fps))

    def track_near(i):
        parts = [by_frame[f] for f in (i - k_back, i) if f in by_frame]
        return pd.concat(parts) if parts else track.iloc[:0]

    ball_px = track[track["kind"] == "ball"].set_index("frame")[["px_x", "px_y"]]

    pitch = options.read_pitch(d)
    direction = options.attack_directions(track)
    pauses, verdicts = {}, []
    for e in ev.itertuples():
        pauses.setdefault(options.decision_frame(e, poss, fps), e)

    mini = MiniMap(px(470))
    mini.scale = (CONFIG.length / pitch[0], CONFIG.width / pitch[1])  # m -> template cm
    texts = Texts(S)
    raw_path = os.path.join(d, "events_raw.mp4")
    target = os.path.join(d, "events.mp4")

    with sv.VideoSink(raw_path, info) as sink:
        frames = sv.get_video_frames_generator(source, end=n)
        for i, frame in enumerate(tqdm(frames, total=n, desc="rendering")):
            rows = by_frame.get(i)
            people = rows[rows["kind"] != "ball"] if rows is not None else track.iloc[:0]
            pos = {r.track_id: (int(r.px_x), int(r.px_y)) for r in people.itertuples()}
            active = ev[(ev.start_frame <= i) & (i <= ev.end_frame + linger)]
            glow = np.zeros((H // 2, W // 2, 3), np.uint8)
            half = lambda p: (p[0] // 2, p[1] // 2)  # noqa: E731
            pulse = 0.5 + 0.5 * math.sin(i / fps * 2 * math.pi * 1.4)

            # ---- ground discs under every player
            discs = frame.copy()
            sizes = {}
            for r in people.itertuples():
                k = 0.55 + 0.75 * r.px_y / H  # nearer the camera = bigger
                sizes[r.track_id] = k
                cv2.ellipse(discs, pos[r.track_id], (px(30 * k), px(11 * k)), 0, 0, 360,
                            team_c[r.team], -1, cv2.LINE_AA)
            cv2.addWeighted(discs, 0.38, frame, 0.62, 0, frame)

            # ---- glow layer: ball trail, player on the ball, events
            trail = ball_px.reindex(range(i - trail_n, i + 1)).dropna()
            tp = trail.to_numpy().astype(int)
            for j in range(1, len(tp)):
                a = j / len(tp)
                cv2.line(glow, half(tp[j - 1]), half(tp[j]),
                         tuple(int(c * a) for c in WHITE), max(1, int(px(7) * a)),
                         cv2.LINE_AA)
            h_id = holder[i]
            if h_id in pos:
                k, c = sizes[h_id], team_c[int(people[people.track_id == h_id].team.iloc[0])]
                cv2.ellipse(glow, half(pos[h_id]),
                            (px(22 * k + 5 * pulse), px(8 * k + 2 * pulse)), 0, 0, 360,
                            c, px(5), cv2.LINE_AA)
            paths = []
            for e in active.itertuples():
                if e.from_id not in pos or e.to_id not in pos:
                    continue
                col = PASS_C if e.type == "pass" else TURN_C
                full = arc(pos[e.from_id], pos[e.to_id])
                span = max(1, e.end_frame - e.start_frame)
                prog = min(1.0, (i - e.start_frame + 1) / span)
                fade = 1.0 if i <= e.end_frame else max(
                    0.0, 1 - (i - e.end_frame) / linger)
                pts = full[:max(2, int(len(full) * prog))]
                paths.append((e, pts, full, col, fade))
                cv2.polylines(glow, [pts // 2], False,
                              tuple(int(c * fade) for c in col), px(6), cv2.LINE_AA)
                if e.type == "turnover" and 0 <= i - e.end_frame < 0.7 * fps:
                    grow = (i - e.end_frame) / (0.7 * fps)
                    k = sizes[e.to_id]
                    cv2.ellipse(glow, half(pos[e.to_id]),
                                (px((22 + 50 * grow) * k / 1), px((8 + 18 * grow) * k)),
                                0, 0, 360, tuple(int(c * (1 - grow)) for c in TURN_C),
                                px(4), cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), px(5))
            frame = cv2.add(frame, cv2.resize(glow, (W, H)))

            # ---- live options for the player on the ball
            if h_id in pos:
                h_team = int(people[people.track_id == h_id].team.iloc[0])
                live = options.pass_options(options.snapshot(
                    track_near(i), i, fps), h_id, direction[h_team], pitch)
                if len(live):
                    live = live[~live["offside"]
                                & (live["safe"] >= options.MIN_SAFE_SHOWN)].head(3)
                lines = frame.copy()
                for n_, o in enumerate(live.itertuples()):
                    if o.to_id in pos:
                        cv2.line(lines, pos[h_id], pos[o.to_id],
                                 GOLD if n_ == 0 else WHITE, px(3 if n_ == 0 else 2),
                                 cv2.LINE_AA)
                cv2.addWeighted(lines, 0.55, frame, 0.45, 0, frame)

            # ---- crisp layer
            for r in people.itertuples():
                k, c, p = sizes[r.track_id], team_c[r.team], pos[r.track_id]
                on_ball = r.track_id == h_id
                cv2.ellipse(frame, p, (px(30 * k), px(11 * k)), 0, 0, 360,
                            WHITE if on_ball else c, px(3 if on_ball else 2),
                            cv2.LINE_AA)
                hidden = (p[0] < px(530) and p[1] > H - mini.h - px(60)) or (
                    p[0] < px(580) and p[1] < px(240))  # behind a panel
                if r.kind != "referee" and not hidden:
                    texts.add((p[0], p[1] + px(14 * k)), r.track_id, "tag", WHITE,
                              "ma", stroke=2)
                if on_ball and not hidden:
                    top = (p[0], p[1] - px(118 * k))
                    tw = texts.width("ON THE BALL", "tag") + px(22)
                    panel(frame, (top[0] - tw // 2, top[1] - px(26)),
                          (top[0] + tw // 2, top[1]), px(8), c, 0.95)
                    tri = np.array([(top[0] - px(7), top[1] - 1), (top[0] + px(7), top[1] - 1),
                                    (top[0], top[1] + px(9))], np.int32)
                    cv2.fillPoly(frame, [tri], c, cv2.LINE_AA)
                    texts.add((top[0], top[1] - px(13)), "ON THE BALL", "tag", BLACK, "mm")
            for e, pts, full, col, fade in paths:
                shade = tuple(int(c * (0.35 + 0.65 * fade)) for c in col)
                cv2.polylines(frame, [pts], False, shade, px(3), cv2.LINE_AA)
                arrow_head(frame, pts, shade, px(13))
                if i > e.end_frame and fade > 0.15:
                    mid = full[len(full) // 2]
                    label = f"{e.length_m:.0f} m"
                    tw = texts.width(label, "small") + px(20)
                    panel(frame, (mid[0] - tw // 2, mid[1] - px(15)),
                          (mid[0] + tw // 2, mid[1] + px(15)), px(12), PANEL, 0.85)
                    texts.add((int(mid[0]), int(mid[1])), label, "small", col, "mm")
            if i in ball_px.index and not np.isnan(ball_px.loc[i, "px_x"]):
                b = (int(ball_px.loc[i, "px_x"]), int(ball_px.loc[i, "px_y"]))
                cv2.circle(frame, b, px(9), WHITE, px(2), cv2.LINE_AA)

            # ---- scoreboard
            done = ev[ev.end_frame <= i]
            x0, y0, bw, bh = px(36), px(32), px(520), px(190)
            panel(frame, (x0, y0), (x0 + bw, y0 + bh), px(18))
            texts.add((x0 + px(22), y0 + px(14)), "LIVE MATCH ANALYSIS", "small", MUTED)
            texts.add((x0 + bw - px(22), y0 + px(8)),
                      f"{int(i / fps // 60):02d}:{i / fps % 60:04.1f}", "head", WHITE, "ra")
            texts.add((x0 + bw - px(190), y0 + px(52)), "PASSES", "tag", MUTED, "ma")
            texts.add((x0 + bw - px(70), y0 + px(52)), "BALL WON", "tag", MUTED, "ma")
            for t in (0, 1):
                y = y0 + px(76 + 36 * t)
                cv2.rectangle(frame, (x0 + px(22), y), (x0 + px(30), y + px(26)),
                              team_c[t], -1)
                texts.add((x0 + px(42), y - px(2)), names[t], "body", WHITE)
                texts.add((x0 + bw - px(190), y - px(2)),
                          ((done.type == "pass") & (done.team == t)).sum(), "body",
                          WHITE, "ma")
                texts.add((x0 + bw - px(70), y - px(2)),
                          ((done.type == "turnover") & (done.team != t)).sum(), "body",
                          WHITE, "ma")
            tot = control[i].sum()
            share = control[i, 0] / tot if tot else 0.5
            bx0, bx1, by = x0 + px(22), x0 + bw - px(22), y0 + bh - px(24)
            split = int(bx0 + (bx1 - bx0) * share)
            cv2.rectangle(frame, (bx0, by), (split, by + px(8)), team_c[0], -1)
            cv2.rectangle(frame, (split + px(3), by), (bx1, by + px(8)), team_c[1], -1)
            if tot:
                texts.add((bx0, by - px(4)), f"{share:.0%}", "tag", WHITE, "ld")
                texts.add((bx1, by - px(4)), f"{1 - share:.0%}", "tag", WHITE, "rd")
                texts.add(((bx0 + bx1) // 2, by - px(4)), "POSSESSION", "tag", MUTED, "md")

            # ---- event banner
            if len(active):
                e = active.iloc[-1]
                age = i - e.start_frame
                left = e.end_frame + linger - i
                a = min(1.0, age / (0.2 * fps), left / (0.4 * fps))
                col = PASS_C if e.type == "pass" else TURN_C
                title = "PASS" if e.type == "pass" else "BALL WON"
                who = (f"#{e.from_id}  ›  #{e.to_id}" if e.type == "pass"
                       else f"#{e.to_id}  from  #{e.from_id}")
                tw = texts.width(title, "big") + texts.width(who, "body") + px(90)
                cx, ty = W // 2, px(40) - int((1 - a) * px(30))
                panel(frame, (cx - tw // 2, ty), (cx + tw // 2, ty + px(64)), px(16),
                      PANEL, 0.82 * a)
                if a > 0.5:
                    cv2.rectangle(frame, (cx - tw // 2 + px(14), ty + px(14)),
                                  (cx - tw // 2 + px(20), ty + px(50)), col, -1)
                    texts.add((cx - tw // 2 + px(34), ty + px(34)), title, "big", col, "lm")
                    texts.add((cx + tw // 2 - px(24), ty + px(33)), who, "body", WHITE, "rm")

            # ---- mini map
            mm = mini.base.copy()
            recent = ev[(ev.end_frame <= i) & (ev.end_frame > i - 6 * fps)]
            for e in recent.itertuples():
                f_ = 1 - (i - e.end_frame) / (6 * fps)
                col = tuple(int(c * (0.25 + 0.75 * f_)) for c in
                            (PASS_C if e.type == "pass" else TURN_C))
                cv2.arrowedLine(mm, mini.m(e.start_x, e.start_y), mini.m(e.end_x, e.end_y),
                                col, 2, cv2.LINE_AA, tipLength=0.12)
            for r in people.itertuples():
                if np.isnan(r.x_m):
                    continue
                c = mini.m(r.x_m, r.y_m)
                on_ball = r.track_id == h_id
                cv2.circle(mm, c, px(9 if on_ball else 7), team_c[r.team], -1, cv2.LINE_AA)
                cv2.circle(mm, c, px(9 if on_ball else 7), WHITE if on_ball else PANEL,
                           px(2 if on_ball else 1), cv2.LINE_AA)
            if rows is not None:
                b = rows[(rows["kind"] == "ball") & rows["x_m"].notna()]
                if len(b):
                    c = mini.m(b.x_m.iloc[0], b.y_m.iloc[0])
                    cv2.circle(mm, c, px(5), WHITE, -1, cv2.LINE_AA)
                    cv2.circle(mm, c, px(5), BLACK, 1, cv2.LINE_AA)
            mini.paste(frame, mm, px(36), H - mini.h - px(36))

            out = texts.flush(frame)  # kept clean: the pause is built on it

            # ---- verdict once the pass has arrived
            shown = out
            for e, (title, col, sub) in verdicts:
                if e.end_frame <= i < e.end_frame + int(2.4 * fps):
                    shown = out.copy()
                    caption(shown, texts, "DECISION REVIEW", title, sub, col, px)
                    shown = texts.flush(shown)
            sink.write_frame(shown)

            # ---- pause before the pass: show and play out the options
            e = pauses.get(i)
            if e is not None and e.from_id in pos:
                snap = options.snapshot(track_near(i), i, fps)
                opts = options.pass_options(snap, e.from_id, direction[e.team], pitch)
                if len(opts) and (~opts["offside"]).any():
                    verdicts.append((e, verdict_text(e, opts)))
                    to_px = None
                    known = people.dropna(subset=["x_m"])
                    if len(known) >= 6:
                        Hm, _ = cv2.findHomography(
                            known[["x_m", "y_m"]].to_numpy(np.float32),
                            known[["px_x", "px_y"]].to_numpy(np.float32), cv2.RANSAC, 8.0)
                        if Hm is not None:
                            def to_px(xy, Hm=Hm):
                                q = Hm @ np.array([xy[0], xy[1], 1.0])
                                if abs(q[2]) < 1e-6:
                                    return None
                                return (int(q[0] / q[2]), int(q[1] / q[2]))
                    for img in pause_frames(out, texts, e, opts, snap, pos, sizes,
                                            team_c, px, fps, to_px):
                        sink.write_frame(img)

    # re-encode so it plays everywhere (QuickTime, browsers, phones)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw_path, "-c:v",
                    "h264_videotoolbox", "-b:v", "10M", "-pix_fmt", "yuv420p", target],
                   check=True)
    os.remove(raw_path)
    return target


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--names", default="TEAM A,TEAM B")
    ap.add_argument("--colors", default="#FF5C8A,#35C9FF")
    a = ap.parse_args(argv)
    print(render(a.source, a.dir, a.names.split(","),
                 [bgr(c) for c in a.colors.split(",")]))


if __name__ == "__main__":
    main()
