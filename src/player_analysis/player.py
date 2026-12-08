"""Follow one player: spotlight video, reel of their moments, and a report.

Run after `events` and `options`. Choose the player in one of three ways:

    player-analysis player --source clip.mp4 --dir out/clip --list 5     # ids.jpg at 5 s
    player-analysis player --source clip.mp4 --dir out/clip --id 13
    player-analysis player --source clip.mp4 --dir out/clip --pick       # click the player
    player-analysis player --source clip.mp4 --dir out/clip --at 5,640,360

`--id` takes several numbers (`--id 13,27`) when the same player was given more
than one number, for example after leaving the picture.

Writes to <dir>/player_<id>/: focus.mp4, reel.mp4, report.png, moments.csv.
"""

import argparse
import os
import subprocess

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm

from . import options
from .render import (
    CONFIG,
    GOLD,
    GOOD,
    MUTED,
    PANEL,
    PASS_C,
    TURN_C,
    WHITE,
    MiniMap,
    Texts,
    panel,
    ring,
)

PEOPLE = ("player", "goalkeeper")
MAX_SPEED = 8.0      # m/s; faster steps are tracking jumps, not running
SPRINT_SPEED = 5.5   # m/s
TRAIL_S = 2.0
REEL_BEFORE_S, REEL_AFTER_S = 2.5, 2.5
BODY_PX = 0.11       # player height as a share of frame height, mid-picture
VERDICT_C = {"best choice": GOOD, "good choice": GOOD,
             "better option available": GOLD, "lost the ball": TURN_C}


# ------------------------------------------------------------------ choosing

def body_height(py: float, H: int) -> float:
    """Rough on-screen height of a player whose feet are at image row py."""
    return H * BODY_PX * (0.55 + 0.9 * py / H)


def nearest_player(df: pd.DataFrame, frame: int, x: float, y: float, H: int):
    """Track id of the player drawn nearest to image point (x, y), or None."""
    now = df[(df["frame"] == frame) & df["kind"].isin(PEOPLE)].dropna(subset=["px_x"])
    if now.empty:
        return None
    h = now["px_y"].map(lambda py: body_height(py, H))
    # distance to the vertical line from feet to head
    dy = np.clip(now["px_y"] - y, 0, h) - (now["px_y"] - y)
    d = np.hypot(now["px_x"] - x, dy)
    return int(now.loc[d.idxmin(), "track_id"]) if d.min() < 0.08 * H else None


def read_frame(source: str, frame: int) -> np.ndarray:
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {frame} of {source}")
    return img


def label_ids(img: np.ndarray, df: pd.DataFrame, frame: int) -> np.ndarray:
    H = img.shape[0]
    px = lambda n: max(1, int(n * H / 1080))  # noqa: E731
    texts = Texts(H / 1080 * 1.4)
    now = df[(df["frame"] == frame) & df["kind"].isin(PEOPLE)].dropna(subset=["px_x"])
    for r in now.itertuples():
        p = (int(r.px_x), int(r.px_y))
        top = int(r.px_y - body_height(r.px_y, H)) - px(34)
        s = f"{int(r.track_id)}"
        w = texts.width(s, "body") + px(20)
        ring(img, p, 1.0, GOLD, px, 3)
        panel(img, (p[0] - w // 2, top), (p[0] + w // 2, top + px(40)), px(8), PANEL, 0.9)
        texts.add((p[0], top + px(20)), s, "body", GOLD, "mm")
    return texts.flush(img)


def pick(source: str, df: pd.DataFrame, fps: float, total: int) -> int:
    """Window with a time slider; click the player, then press Enter."""
    win = "Space: play/pause   Click: choose the player   Enter: confirm   Esc: cancel"
    state = {"frame": 0, "id": None, "dirty": True, "play": True}
    cap = cv2.VideoCapture(source)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    view = min(1.0, 1280 / W)

    def on_time(v):
        state.update(frame=v, dirty=True)

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["play"] = False
            found = nearest_player(df, state["frame"], x / view, y / view, H)
            if found is not None:
                state.update(id=found, dirty=True)

    cv2.namedWindow(win)
    cv2.createTrackbar("frame", win, 0, max(1, total - 1), on_time)
    cv2.setMouseCallback(win, on_click)
    while True:
        if state["dirty"]:
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != state["frame"]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, state["frame"])
            ok, img = cap.read()
            if ok:
                img = label_ids(img, df, state["frame"])
                if state["id"] is not None:
                    cv2.putText(img, f"chosen: {state['id']}", (40, H - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.6, GOLD, 4, cv2.LINE_AA)
                cv2.imshow(win, cv2.resize(img, None, fx=view, fy=view))
            state["dirty"] = False
        key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
        if key == 32:
            state["play"] = not state["play"]
        if state["play"]:
            state.update(frame=(state["frame"] + 1) % total, dirty=True)
            cv2.setTrackbarPos("frame", win, state["frame"])
        if key in (13, 10) and state["id"] is not None:
            break
        if key == 27:
            state["id"] = None
            break
    cap.release()
    cv2.destroyAllWindows()
    if state["id"] is None:
        raise SystemExit("no player chosen")
    return state["id"]


# ------------------------------------------------------------------ numbers

def movement(me: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Per-frame speed and running distance, ignoring tracking jumps."""
    me = me.sort_values("frame").drop_duplicates("frame").set_index("frame")
    step = np.hypot(me["x_m"].diff(), me["y_m"].diff())
    gap = me.index.to_series().diff()
    speed = (step / gap * fps).where((gap <= 3) & step.notna())
    speed = speed.where(speed <= MAX_SPEED)
    me["speed"] = speed.rolling(int(fps * 0.4) | 1, center=True, min_periods=1).median()
    me["dist"] = (me["speed"].fillna(0) * gap.fillna(0) / fps).cumsum()
    return me


def summary(me: pd.DataFrame, mine: dict, fps: float, clip_s: float) -> dict:
    seen = len(me) / fps
    dec = mine["decisions"]
    return {
        "seen_s": seen, "clip_s": clip_s,
        "distance_m": float(me["dist"].iloc[-1]) if len(me) else 0.0,
        "top_speed": float(me["speed"].quantile(0.9)) if me["speed"].notna().any() else 0.0,
        "sprint_s": float((me["speed"] >= SPRINT_SPEED).sum() / fps),
        "on_ball_s": float(mine["spells"]["duration_s"].sum()),
        "touches": len(mine["spells"]),
        "passes": int((mine["made"]["type"] == "pass").sum()),
        "received": int((mine["got"]["type"] == "pass").sum()),
        "lost": int((mine["made"]["type"] == "turnover").sum()),
        "won": int((mine["got"]["type"] == "turnover").sum()),
        "good": int(dec["verdict"].isin(["best choice", "good choice"]).sum()),
        "better": int((dec["verdict"] == "better option available").sum()),
    }


def collect(d: str, ids: list) -> dict:
    def read(name):
        path = os.path.join(d, name)
        return pd.read_csv(path) if os.path.exists(path) and os.path.getsize(path) > 2 \
            else pd.DataFrame()

    poss, ev, dec = read("possession.csv"), read("events.csv"), read("decisions.csv")
    empty_ev = pd.DataFrame(columns=["type", "from_id", "to_id", "start_frame", "end_frame",
                                     "start_s", "start_x", "start_y", "end_x", "end_y"])
    ev = ev if len(ev) else empty_ev
    ev = ev[ev["type"] != "restart"]
    return {
        "spells": poss[poss["track_id"].isin(ids)] if len(poss) else
        pd.DataFrame(columns=["start_frame", "end_frame", "start_s", "duration_s"]),
        "made": ev[ev["from_id"].isin(ids)],
        "got": ev[ev["to_id"].isin(ids)],
        "decisions": dec[dec["player"].isin(ids)] if len(dec) else
        pd.DataFrame(columns=["frame", "time_s", "verdict", "best_option", "outcome"]),
    }


def moments(mine: dict, fps: float, total: int) -> list:
    """Frame ranges around each time the player is on the ball, merged."""
    spans = []
    for s in mine["spells"].itertuples():
        spans.append((s.start_frame, s.end_frame))
    for e in mine["made"].itertuples():
        spans.append((e.start_frame, e.end_frame))
    spans = sorted((max(0, int(a - REEL_BEFORE_S * fps)),
                    min(total - 1, int(b + REEL_AFTER_S * fps))) for a, b in spans)
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + int(fps):
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


# ------------------------------------------------------------------ drawing

def spotlight(frame: np.ndarray, centre, radius: int) -> np.ndarray:
    """Darken the picture except around one point."""
    H, W = frame.shape[:2]
    k = 8
    mask = np.zeros((H // k, W // k), np.float32)
    cv2.circle(mask, (centre[0] // k, centre[1] // k), max(2, radius // k), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), radius / k * 0.45)
    mask = cv2.resize(mask, (W, H))[..., None]
    return (frame * (0.55 + 0.45 * mask)).astype(np.uint8)


def stat_panel(img, texts, px, name, team_c, rows, note):
    x0, y0, w = px(28), px(28), px(360)
    h = px(86) + px(40) * len(rows) + (px(34) if note else 0)
    panel(img, (x0, y0), (x0 + w, y0 + h), px(16), PANEL, 0.85)
    cv2.rectangle(img, (x0 + px(18), y0 + px(20)), (x0 + px(24), y0 + px(62)), team_c, -1)
    texts.add((x0 + px(38), y0 + px(14)), "PLAYER FOCUS", "tag", MUTED)
    texts.add((x0 + px(38), y0 + px(34)), name, "head", WHITE)
    y = y0 + px(92)
    for label, value in rows:
        texts.add((x0 + px(22), y), label, "small", MUTED)
        texts.add((x0 + w - px(22), y - px(4)), value, "body", WHITE, "ra")
        y += px(40)
    if note:
        texts.add((x0 + px(22), y), note, "small", GOLD)


def render(source, d, ids, name, color, me, mine, fps, pitch):
    out_dir = os.path.join(d, f"player_{ids[0]}")
    os.makedirs(out_dir, exist_ok=True)
    info = sv.VideoInfo.from_video_path(source)
    H, W = info.height, info.width
    total = int(me.attrs["total"])
    px = lambda n: max(1, int(n * H / 1080))  # noqa: E731
    team_c = tuple(int(c) for c in color)
    texts = Texts(H / 1080)
    mini = MiniMap(px(420))
    mini.scale = (CONFIG.length / pitch[0], CONFIG.width / pitch[1])
    spans = moments(mine, fps, total)
    in_reel = np.zeros(total, bool)
    for a, b in spans:
        in_reel[a:b + 1] = True
    on_ball = np.zeros(total, bool)
    for s in mine["spells"].itertuples():
        on_ball[int(s.start_frame):int(s.end_frame) + 1] = True
    verdict_at = {int(r.frame): r for r in mine["decisions"].itertuples()}
    touches_by = np.cumsum(np.bincount(mine["spells"]["start_frame"].astype(int),
                                       minlength=total)[:total])
    trail_n = int(TRAIL_S * fps)

    paths = {k: os.path.join(out_dir, f"{k}.raw.mp4") for k in ("focus", "reel")}
    sinks = {k: cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
             for k, p in paths.items()}
    verdict, verdict_until = None, -1
    seen = 0
    frames = sv.get_video_frames_generator(source, end=total)
    for f, frame in enumerate(tqdm(frames, total=total, desc="player video")):
        here = me.loc[f] if f in me.index else None
        visible = here is not None and not np.isnan(here["px_x"])
        img = frame
        if visible:
            seen += 1
            p = (int(here["px_x"]), int(here["px_y"]))
            body = int(body_height(p[1], H))
            img = spotlight(frame, (p[0], p[1] - body // 2), int(body * 1.9))
            trail = me.loc[max(0, f - trail_n):f].dropna(subset=["px_x"])
            pts = trail[["px_x", "px_y"]].to_numpy(np.int32)
            for i in range(1, len(pts)):
                if np.hypot(*(pts[i] - pts[i - 1])) < 0.12 * H:  # not across a camera move
                    cv2.line(img, tuple(pts[i - 1]), tuple(pts[i]), team_c,
                             max(1, int(px(6) * i / len(pts))), cv2.LINE_AA)
            k = body / (H * BODY_PX)
            ring(img, p, k, GOLD if on_ball[f] else team_c, px, 5)
            tip = (p[0], p[1] - body - px(18))
            tri = np.array([tip, (tip[0] - px(14), tip[1] - px(24)),
                            (tip[0] + px(14), tip[1] - px(24))], np.int32)
            cv2.fillPoly(img, [tri], GOLD, cv2.LINE_AA)
            tag = name + ("  ON THE BALL" if on_ball[f] else "")
            tw = texts.width(tag, "small") + px(24)
            top = tip[1] - px(24) - px(40)
            panel(img, (p[0] - tw // 2, top), (p[0] + tw // 2, top + px(34)), px(8), PANEL, 0.9)
            texts.add((p[0], top + px(17)), tag, "small", GOLD if on_ball[f] else WHITE, "mm")
        else:
            img = frame.copy()

        speed = here["speed"] if visible and not np.isnan(here["speed"]) else None
        dist = me["dist"].loc[:f].iloc[-1] if (me.index <= f).any() else 0.0
        rows = [("DISTANCE", f"{dist:.0f} m"),
                ("SPEED", f"{speed * 3.6:.0f} km/h" if speed is not None else "-"),
                ("TOUCHES", f"{int(touches_by[f])}"),
                ("IN PICTURE", f"{seen / fps:.0f} s of {(f + 1) / fps:.0f} s")]
        stat_panel(img, texts, px, name, team_c, rows, None if visible else "NOT IN PICTURE")

        m = mini.base.copy()
        past = me.loc[:f].dropna(subset=["x_m"])
        pts = np.array([mini.m(x, y) for x, y in zip(past["x_m"], past["y_m"])], np.int32)
        if len(pts) > 1:
            cv2.polylines(m, [pts], False, team_c, 1, cv2.LINE_AA)
        if visible and not np.isnan(here["x_m"]):
            cv2.circle(m, mini.m(here["x_m"], here["y_m"]), px(7), GOLD, -1, cv2.LINE_AA)
        mini.paste(img, m, px(28), H - mini.h - px(28))

        if f in verdict_at:
            verdict, verdict_until = verdict_at[f], f + int(3.0 * fps)
        if verdict is not None and f <= verdict_until:
            c = VERDICT_C.get(verdict.verdict, WHITE)
            line1 = str(verdict.verdict).upper()
            line2 = f"best option: {verdict.best_option}"
            tw = max(texts.width(line1, "big"), texts.width(line2, "body")) + px(70)
            cx, y0 = W // 2 + px(120), H - px(160)
            panel(img, (cx - tw // 2, y0), (cx + tw // 2, y0 + px(112)), px(18), PANEL, 0.92)
            cv2.rectangle(img, (cx - tw // 2, y0 + px(16)),
                          (cx - tw // 2 + px(6), y0 + px(96)), c, -1)
            texts.add((cx, y0 + px(42)), line1, "big", c, "mm")
            texts.add((cx, y0 + px(86)), line2, "body", WHITE, "mm")

        img = texts.flush(img)
        sinks["focus"].write(img)
        if in_reel[f]:
            sinks["reel"].write(img)

    out = {}
    for k, sink in sinks.items():
        sink.release()
        target = os.path.join(out_dir, f"{k}.mp4")
        if k == "reel" and not spans:
            os.remove(paths[k])
            continue
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", paths[k], "-c:v",
                        "h264_videotoolbox", "-b:v", "10M", "-pix_fmt", "yuv420p", target],
                       check=True)
        os.remove(paths[k])
        out[k] = target
    return out_dir, out


def report(out_dir, name, color, me, mine, stats, pitch, ids):
    """One-page picture: where the player was, what they did, the numbers."""
    Wd, Hd = 1800, 1100
    img = np.full((Hd, Wd, 3), PANEL, np.uint8)
    texts = Texts(1.25)
    team_c = tuple(int(c) for c in color)
    mini = MiniMap(1060)
    mini.scale = (CONFIG.length / pitch[0], CONFIG.width / pitch[1])
    m = mini.base.copy()

    pos = me.dropna(subset=["x_m"])
    if len(pos):
        heat = np.zeros(m.shape[:2], np.float32)
        for x, y in zip(pos["x_m"], pos["y_m"]):
            q = mini.m(x, y)
            if 0 <= q[1] < heat.shape[0] and 0 <= q[0] < heat.shape[1]:
                heat[q[1], q[0]] += 1
        heat = cv2.GaussianBlur(heat, (0, 0), mini.w * 0.035)
        if heat.max() > 0:
            heat /= heat.max()
            hot = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            a = np.clip(heat * 1.6, 0, 0.85)[..., None]
            m = (m * (1 - a) + hot * a).astype(np.uint8)
    for e in mine["made"].itertuples():
        c = PASS_C if e.type == "pass" else TURN_C
        a, b = mini.m(e.start_x, e.start_y), mini.m(e.end_x, e.end_y)
        cv2.arrowedLine(m, a, b, c, 3, cv2.LINE_AA, tipLength=0.08)
    for e in mine["got"].itertuples():
        cv2.circle(m, mini.m(e.end_x, e.end_y), 9,
                   GOOD if e.type == "turnover" else WHITE, 2, cv2.LINE_AA)

    x0, y0 = 60, 190
    mini.paste(img, m, x0, y0)
    cv2.rectangle(img, (60, 62), (70, 130), team_c, -1)
    texts.add((90, 52), "PLAYER REPORT", "small", MUTED)
    texts.add((90, 84), name, "big", WHITE)
    texts.add((60, y0 + mini.h + 18), "Heat: where the player spent time.   Arrows: passes "
              "(cyan) and balls lost (red).", "small", MUTED)
    texts.add((60, y0 + mini.h + 50), "Rings: ball received (white), ball won (green).",
              "small", MUTED)

    x = x0 + mini.w + 70
    rows = [
        ("In picture", f"{stats['seen_s']:.0f} s of {stats['clip_s']:.0f} s"),
        ("Distance", f"{stats['distance_m']:.0f} m"),
        ("Fast running speed", f"{stats['top_speed'] * 3.6:.0f} km/h"),
        ("Sprinting", f"{stats['sprint_s']:.1f} s"),
        ("On the ball", f"{stats['on_ball_s']:.1f} s in {stats['touches']} spells"),
        ("Passes made / received", f"{stats['passes']} / {stats['received']}"),
        ("Ball lost / won", f"{stats['lost']} / {stats['won']}"),
        ("Decisions: good / better available", f"{stats['good']} / {stats['better']}"),
    ]
    y = 200
    for label, value in rows:
        texts.add((x, y), label, "small", MUTED)
        texts.add((x, y + 28), value, "head", WHITE)
        y += 86
    texts.add((x, y + 6), "DECISIONS", "small", MUTED)
    y += 42
    dec = mine["decisions"]
    if dec.empty:
        texts.add((x, y), "none detected in this clip", "body", WHITE)
    for r in dec.head(4).itertuples():
        c = VERDICT_C.get(r.verdict, WHITE)
        cv2.rectangle(img, (x, y + 4), (x + 6, y + 56), c, -1)
        texts.add((x + 20, y), f"{r.time_s:.1f} s   {str(r.verdict).upper()}", "body", c)
        texts.add((x + 20, y + 32), f"best option: {r.best_option}", "small", WHITE)
        y += 72
    texts.add((60, Hd - 50), f"Track numbers used: {', '.join(map(str, ids))}.  Distance and "
              "speed are estimates from the camera view and cover only the time in picture.",
              "small", MUTED)
    img = texts.flush(img)
    path = os.path.join(out_dir, "report.png")
    cv2.imwrite(path, img)
    return path


# ------------------------------------------------------------------ command

def main(argv=None):
    ap = argparse.ArgumentParser(prog="player-analysis player")
    ap.add_argument("--source", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--id", help="track number(s) of the player, comma separated")
    ap.add_argument("--at", help="TIME,X,Y: the player nearest that point of the picture")
    ap.add_argument("--pick", action="store_true", help="choose by clicking in a window")
    ap.add_argument("--list", type=float, metavar="TIME",
                    help="only write ids.jpg: the picture at TIME with every number")
    ap.add_argument("--name", help="name shown in the video (default: #number)")
    ap.add_argument("--color", default="#35C9FF")
    a = ap.parse_args(argv)

    df = pd.read_csv(os.path.join(a.dir, "tracking_clean.csv"))
    t = df.drop_duplicates("frame").sort_values("frame")
    fps = float(1 / np.median(np.diff(t["time_s"]) / np.diff(t["frame"])))
    total = int(df["frame"].max()) + 1
    H = sv.VideoInfo.from_video_path(a.source).height

    if a.list is not None:
        f = int(a.list * fps)
        path = os.path.join(a.dir, "ids.jpg")
        cv2.imwrite(path, label_ids(read_frame(a.source, f), df, f))
        print(path)
        return
    if a.id:
        ids = [int(v) for v in a.id.split(",")]
    elif a.at:
        ts, x, y = (float(v) for v in a.at.split(","))
        found = nearest_player(df, int(ts * fps), x, y, H)
        if found is None:
            raise SystemExit("no player near that point at that time")
        ids = [found]
    elif a.pick:
        ids = [pick(a.source, df, fps, total)]
    else:
        raise SystemExit("choose a player with --id, --at or --pick (see --list)")

    me = df[df["track_id"].isin(ids) & df["kind"].isin(PEOPLE)]
    if me.empty:
        raise SystemExit(f"no player with number {ids}")
    me = movement(me, fps)
    me.attrs["total"] = total
    mine = collect(a.dir, ids)
    pitch = options.read_pitch(a.dir)
    name = a.name or f"#{ids[0]}"
    h = a.color.lstrip("#")
    color = tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))
    stats = summary(me, mine, fps, total / fps)

    out_dir, videos = render(a.source, a.dir, ids, name, color, me, mine, fps, pitch)
    spans = moments(mine, fps, total)
    pd.DataFrame([{"start_s": s / fps, "end_s": e / fps} for s, e in spans]).to_csv(
        os.path.join(out_dir, "moments.csv"), index=False, float_format="%.2f")
    path = report(out_dir, name, color, me, mine, stats, pitch, ids)
    print(f"player {ids}: in picture {stats['seen_s']:.1f} s of {stats['clip_s']:.1f} s, "
          f"{stats['distance_m']:.0f} m, {stats['touches']} spells on the ball, "
          f"{len(spans)} moments in the reel")
    for p in [*videos.values(), path]:
        print(p)


if __name__ == "__main__":
    main()
