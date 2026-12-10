"""Rough movement analysis for a player followed in hand-held footage.

There is no pitch map here, so positions are estimated: distance from the
camera comes from how tall the player appears, direction from where they are in
the picture plus how far the camera has panned. Expect errors of a few metres.
Used by `player-analysis follow --report`.
"""

import cv2
import numpy as np
import pandas as pd

from .render import GOLD, GOOD, MUTED, PANEL, PASS_C, TURN_C, WHITE, Texts

FOCAL_PX_AT_1920 = 1480.0   # typical phone main camera filming video at 1x zoom
RUN_SPEED = 2.5             # m/s: faster than this, sustained, is a run
RUN_MIN_S = 0.8
BANDS = [("standing / walking", 0.0, 1.5), ("jogging", 1.5, 3.0),
         ("running", 3.0, 4.5), ("sprinting", 4.5, 99.0)]
MAX_SPEED = 7.5             # m/s; faster is an estimation error


def camera_motion(source: str, total: int) -> pd.DataFrame:
    """How far the picture shifts between frames (the camera panning)."""
    cap = cv2.VideoCapture(source)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    size = (480, 270)
    win = cv2.createHanningWindow(size, cv2.CV_32F)
    prev, rows = None, []
    for f in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY).astype(np.float32)
        dx = 0.0 if prev is None else cv2.phaseCorrelate(prev, g, win)[0][0] * w / size[0]
        rows.append((f, dx))
        prev = g
    cap.release()
    return pd.DataFrame(rows, columns=["frame", "dx"])


def ground_track(boxes: dict, cam: pd.DataFrame, width: int, fps: float,
                 height_m: float, zoom: float = 1.0) -> pd.DataFrame:
    """Estimated position on the ground, in metres from where the camera stands
    (x to the right, y away from the camera, as the camera faced at the start)."""
    focal = FOCAL_PX_AT_1920 * zoom * width / 1920
    yaw = -(cam["dx"].cumsum() / focal).to_numpy()
    frames = np.array(sorted(f for f in boxes if f < len(yaw)))
    b = np.array([boxes[f] for f in frames])
    tall = pd.Series(b[:, 3] - b[:, 1]).rolling(int(fps * 0.7) | 1, center=True,
                                                min_periods=5).median().to_numpy()
    depth = focal * height_m / tall
    off = np.arctan(((b[:, 0] + b[:, 2]) / 2 - width / 2) / focal)
    reach = depth / np.cos(off)
    out = pd.DataFrame({"frame": frames, "x": reach * np.sin(yaw[frames] + off),
                        "y": reach * np.cos(yaw[frames] + off)}).set_index("frame")
    return _moving(out, fps)


def _moving(out: pd.DataFrame, fps: float) -> pd.DataFrame:
    out[["x", "y"]] = out[["x", "y"]].rolling(int(fps) | 1, center=True, min_periods=5).mean()
    gap = out.index.to_series().diff()
    step = np.hypot(out["x"].diff(), out["y"].diff())
    speed = (step / gap * fps).where(gap <= 3)
    out["speed"] = speed.where(speed <= MAX_SPEED)
    out["step"] = (out["speed"] * gap / fps).fillna(0.0)
    return out.dropna(subset=["x", "y"])


def feet_on_ground(box: np.ndarray, frames: np.ndarray, cam, height_m: float) -> np.ndarray:
    """Where each person box stands, from where its feet touch the ground. When the
    picture cuts the feet off, from the top of the head and the person's height."""
    mid = (box[:, 0] + box[:, 2]) / 2
    xy = cam.ground(mid, box[:, 3], frames, height_m)
    cut = box[:, 3] >= cam.height - 6
    if cut.any():
        xy[cut] = cam.ground(mid[cut], box[cut, 1], np.asarray(frames)[cut], height_m,
                             lift=0.97 * height_m)
    return xy


def ground_track_cam(boxes: dict, cam, fps: float, height_m: float) -> pd.DataFrame:
    """As ground_track, with a solved camera (camera.solve)."""
    frames = np.array(sorted(f for f in boxes if f < len(cam.turn)))
    xy = feet_on_ground(np.array([boxes[f] for f in frames]), frames, cam, height_m)
    out = pd.DataFrame({"frame": frames, "x": xy[:, 0], "y": xy[:, 1]}).set_index("frame")
    return _moving(out.dropna(), fps)


def scene_cam(people: pd.DataFrame, cam, height_m: float) -> tuple[np.ndarray, np.ndarray]:
    """As scene, with a solved camera."""
    box = people[["x0", "y0", "x1", "y1"]].to_numpy(float)
    frames = np.minimum(people["frame"].to_numpy(int), len(cam.turn) - 1)
    xy = feet_on_ground(box, frames, cam, height_m)
    top = people.groupby("track_id")[["c0", "c1", "c2"]].transform("median").to_numpy()
    side = pink_bib(top).astype(int)
    far = np.hypot(xy[:, 0], xy[:, 1])
    side[(box[:, 3] >= cam.height - 6) | ~(far >= BYSTANDER_M)] = -1
    return np.nan_to_num(xy, nan=1e6), side


def horizon(people: pd.DataFrame, frame_height: int, total: int) -> tuple[float, np.ndarray]:
    """Where the horizon sits in each frame, from the people in it: the further
    away someone stands, the smaller they are and the higher their feet appear.
    Returns (camera height as a multiple of a person's height, horizon row per frame)."""
    ok = (people["y1"] < frame_height - 6) & (people["y1"] - people["y0"] > 20)
    d = people[ok]
    tall = (d["y1"] - d["y0"]).to_numpy()
    feet = d["y1"].to_numpy()
    frames = d["frame"].to_numpy()
    slopes = []
    for f in np.unique(frames)[::10]:
        m = (frames >= f) & (frames < f + 10)
        if m.sum() >= 12 and np.ptp(tall[m]) > 40:
            slopes.append(np.polyfit(tall[m], feet[m], 1)[0])
    ratio = float(np.median(slopes)) if slopes else 1.3
    row = pd.Series(feet - ratio * tall).groupby(frames).median().reindex(range(total))
    row = row.rolling(21, center=True, min_periods=1).median().interpolate(limit_direction="both")
    return ratio, row.to_numpy()


def ground_point(x, y, frame, yaw, hor, ratio, height_m, width, zoom=1.0) -> np.ndarray | None:
    """A point on the ground in the picture -> metres (same frame as ground_track)."""
    focal = FOCAL_PX_AT_1920 * zoom * width / 1920
    below = y - hor[frame]
    if below < 8:
        return None  # at or above the horizon: not the ground
    depth = focal * ratio * height_m / below
    off = np.arctan((x - width / 2) / focal)
    reach = depth / np.cos(off)
    return np.array([reach * np.sin(yaw[frame] + off), reach * np.cos(yaw[frame] + off)])


# length, width, penalty-area depth and width, goal width, centre-circle radius (metres)
FORMATS = {5: (37.0, 27.0, 6.0, 14.0, 3.66, 3.0), 7: (55.0, 37.0, 9.1, 16.5, 3.66, 5.5),
           9: (73.0, 46.0, 11.9, 29.3, 4.88, 6.4), 11: (100.0, 64.0, 16.5, 40.3, 7.32, 9.15)}


LINES = ("own_line", "attack_line", "near_line", "far_line")


def fit_lines(lines: dict, players: int = 7, width_m: float | None = None) -> dict | None:
    """Rectangle for the pitch from two points on each of: the goal line his team
    defends, the goal line they attack and the near touchline (the far touchline
    too, if it is painted). Without a far line the width is `width_m`, or the
    standard shape for the format."""
    try:
        own, att, near = (np.array(lines[k], float)[:2] for k in LINES[:3])
    except KeyError:
        return None
    if min(len(own), len(att), len(near)) < 2:
        return None

    def unit(v):
        return v / max(1e-9, float(np.linalg.norm(v)))

    along = unit(near[1] - near[0])
    total = along.copy()
    for goal_line in (own, att):        # goal lines run across: turn them a quarter
        d = unit(goal_line[1] - goal_line[0])
        p = np.array([-d[1], d[0]])
        total += p if p @ along >= 0 else -p
    along = unit(total)
    a, b = float((own @ along).mean()), float((att @ along).mean())
    if b < a:
        along, a, b = -along, -a, -b
    length = b - a
    if length < 5:
        return None
    across = np.array([-along[1], along[0]])
    v_near = float((near @ across).mean())
    far = np.array(lines.get("far_line", []), float)[:2]
    if len(far) == 2:
        v_far = float((far @ across).mean())
        wide, side = abs(v_far - v_near), (1.0 if v_far >= v_near else -1.0)
    else:
        shape = FORMATS.get(players, FORMATS[7])
        wide = float(width_m) if width_m else length * shape[1] / shape[0]
        side = 1.0 if float((np.vstack([own, att]) @ across).mean()) >= v_near else -1.0
    if wide < 5:
        return None
    centre = along * (a + b) / 2 + across * (v_near + side * wide / 2)
    return {"centre": centre, "axis": along, "length": float(length), "width": float(wide),
            "from": "lines", "directed": True, "inward": across * side,
            "near_edge": along * (a + b) / 2 + across * v_near,
            "width_from": "far line" if len(far) == 2 else "typed" if width_m else "format"}


def fit_pitch(corners: list, goals: list, players: int = 7, lines: dict | None = None,
              width_m: float | None = None) -> dict | None:
    """Rectangle for the pitch from marked lines, corners (4) or goals (2). Goals are
    given as (own goal, goal attacked), which also sets the attacking direction.
    With goals only, the width follows the standard shape for the format."""
    shape = FORMATS.get(players, FORMATS[7])
    got = fit_lines(lines, players, width_m) if lines else None
    if got:
        return got
    c = np.array(corners, float)
    g = np.array(goals, float)
    if len(c) >= 4 and min(np.linalg.norm(c[i] - c[j]) for i in range(4) for j in range(i)) < 8:
        c = c[:0]       # corners marked on top of each other: not a pitch
    if len(c) >= 4:
        c = c[:4]
        mid = c.mean(axis=0)
        c = c[np.argsort(np.arctan2(*(c - mid).T[::-1]))]      # around the centre
        e = [c[(i + 1) % 4] - c[i] for i in range(4)]
        a_len = (np.linalg.norm(e[0]) + np.linalg.norm(e[2])) / 2
        b_len = (np.linalg.norm(e[1]) + np.linalg.norm(e[3])) / 2
        a_dir, b_dir = e[0] - e[2], e[1] - e[3]
        if len(g) >= 2:        # goals say which way is "along"
            along = g[1] - g[0]
            long_is_a = abs(a_dir @ along) >= abs(b_dir @ along)
        else:
            long_is_a = a_len >= b_len
        axis = a_dir if long_is_a else b_dir
        length, wide = (a_len, b_len) if long_is_a else (b_len, a_len)
        axis = axis / np.linalg.norm(axis)
        directed = len(g) >= 2
        if directed and axis @ (g[1] - g[0]) < 0:
            axis = -axis
        return {"centre": mid, "axis": axis, "length": float(length), "width": float(wide),
                "from": "corners", "directed": directed}
    if len(g) >= 2:
        axis = g[1] - g[0]
        length = float(np.linalg.norm(axis))
        return {"centre": (g[0] + g[1]) / 2, "axis": axis / length, "length": length,
                "width": length * shape[1] / shape[0], "from": "goals", "directed": True}
    return None


def pitch_axis(track: pd.DataFrame) -> np.ndarray:
    """Direction the play mostly runs along: the longest spread of positions."""
    xy = track[["x", "y"]].to_numpy() - track[["x", "y"]].to_numpy().mean(axis=0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    return vt[0]


def runs(track: pd.DataFrame, fps: float, axis: np.ndarray) -> pd.DataFrame:
    fast = (track["speed"] >= RUN_SPEED).to_numpy()
    frames = track.index.to_numpy()
    spans, start = [], None
    for i, on in enumerate(fast):
        if on and start is None:
            start = i
        if start is not None and (not on or i == len(fast) - 1):
            end = i if on else i - 1
            if spans and frames[start] - frames[spans[-1][1]] <= 0.3 * fps:
                spans[-1][1] = end
            else:
                spans.append([start, end])
            start = None
    rows = []
    for a, b in spans:
        seg = track.iloc[a:b + 1]
        dur = (frames[b] - frames[a]) / fps
        if dur < RUN_MIN_S:
            continue
        d = seg[["x", "y"]].iloc[-1].to_numpy() - seg[["x", "y"]].iloc[0].to_numpy()
        net, length = float(np.hypot(*d)), float(seg["step"].sum())
        angle = float(np.degrees(np.arccos(min(1.0, abs(d @ axis) / max(net, 1e-6)))))
        if net / max(length, 1e-6) < 0.85:
            kind = "curved"
        elif angle < 25:
            kind = "straight, along the pitch"
        elif angle <= 65:
            kind = "diagonal"
        else:
            kind = "straight, across the pitch"
        rows.append(dict(start_s=frames[a] / fps, duration_s=dur, length_m=length,
                         top_speed=float(seg["speed"].max()), kind=kind,
                         x0=seg["x"].iloc[0], y0=seg["y"].iloc[0],
                         x1=seg["x"].iloc[-1], y1=seg["y"].iloc[-1]))
    return pd.DataFrame(rows, columns=["start_s", "duration_s", "length_m", "top_speed", "kind",
                                       "x0", "y0", "x1", "y1"])


def ball_moments(ball: pd.DataFrame, fps: float) -> list:
    """Stretches where a ball is seen at the player's feet again and again.
    A single sighting is usually a boot or a spare ball, so those are dropped."""
    q = ball[(ball["dx"].abs() < 0.8) & (ball["dy"].abs() < 0.5) & (ball["size"] < 0.35)]
    fr = np.array(sorted(q["frame"].unique()))
    half = int(fps / 2)
    keep = [f for f in fr if ((fr >= f - half) & (fr <= f + half)).sum() >= 4]
    out = []
    for f in keep:
        if out and f - out[-1][1] <= 1.5 * fps:
            out[-1][1] = int(f)
        else:
            out.append([int(f), int(f)])
    return out


RUN_C = {"straight, along the pitch": PASS_C, "diagonal": GOLD,
         "straight, across the pitch": GOOD, "curved": (200, 130, 255)}


def report(target, name, track, run_table, moments, fps, clip_s):
    Wd, Hd = 1800, 1150
    img = np.full((Hd, Wd, 3), PANEL, np.uint8)
    texts = Texts(1.25)
    # map area
    mx0, my0, mw, mh = 60, 180, 1040, 800
    lo = track[["x", "y"]].min().to_numpy() - 4
    hi = track[["x", "y"]].max().to_numpy() + 4
    lo[1] = min(lo[1], 0.0)
    k = min(mw / (hi[0] - lo[0]), mh / (hi[1] - lo[1]))

    def to(x, y):  # far side of the ground at the top, camera at the bottom
        return (int(mx0 + (x - lo[0]) * k), int(my0 + mh - (y - lo[1]) * k))

    cv2.rectangle(img, (mx0, my0), (mx0 + mw, my0 + mh), (52, 66, 36), -1)
    heat = np.zeros((Hd, Wd), np.float32)
    for x, y in zip(track["x"], track["y"]):
        p = to(x, y)
        if 0 <= p[1] < Hd and 0 <= p[0] < Wd:
            heat[p[1], p[0]] += 1
    heat = cv2.GaussianBlur(heat, (0, 0), max(8.0, 2.2 * k))
    if heat.max() > 0:
        heat /= heat.max()
        hot = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        a = np.clip(heat * 1.7, 0, 0.9)[..., None]
        area = (slice(my0, my0 + mh), slice(mx0, mx0 + mw))
        img[area] = (img[area] * (1 - a[area]) + hot[area] * a[area]).astype(np.uint8)
    for r in run_table.itertuples():
        cv2.arrowedLine(img, to(r.x0, r.y0), to(r.x1, r.y1), RUN_C[r.kind], 3, cv2.LINE_AA,
                        tipLength=0.18)
    for i, (a, b) in enumerate(moments, 1):
        near = track.index[np.argmin(np.abs(track.index - (a + b) // 2))]
        p = to(track.at[near, "x"], track.at[near, "y"])
        cv2.circle(img, p, 16, WHITE, -1, cv2.LINE_AA)
        texts.add(p, str(i), "small", (0, 0, 0), "mm")
    cam = to(0.0, 0.0)
    cam = (int(np.clip(cam[0], mx0 + 20, mx0 + mw - 20)), my0 + mh - 16)
    cv2.drawMarker(img, cam, WHITE, cv2.MARKER_TRIANGLE_UP, 26, 3, cv2.LINE_AA)
    texts.add((cam[0] + 24, cam[1] - 4), "camera", "small", WHITE, "lm")
    bar = int(10 * k)
    cv2.line(img, (mx0 + 24, my0 + 30), (mx0 + 24 + bar, my0 + 30), WHITE, 3)
    texts.add((mx0 + 24 + bar + 12, my0 + 30), "10 m", "small", WHITE, "lm")

    cv2.rectangle(img, (60, 62), (70, 130), GOLD, -1)
    texts.add((90, 52), "PLAYER REPORT  (estimated from hand-held video)", "small", MUTED)
    texts.add((90, 84), name, "big", WHITE)
    y = my0 + mh + 18
    texts.add((60, y), "Heat: where the player spent time, seen from the camera's position. "
              "Arrows: runs.", "small", MUTED)
    texts.add((60, y + 30), "White numbers: moments on the ball. Positions are estimates, "
              "good to a few metres.", "small", MUTED)
    lx = 60
    for kind, c in RUN_C.items():
        cv2.rectangle(img, (lx, y + 70), (lx + 26, y + 82), c, -1)
        texts.add((lx + 34, y + 76), kind, "small", WHITE, "lm")
        lx += 60 + texts.width(kind, "small")

    seen = len(track) / fps
    x = mx0 + mw + 70
    rows = [("Followed", f"{seen:.0f} s of {clip_s:.0f} s"),
            ("Distance covered", f"about {track['step'].sum():.0f} m"),
            ("Fastest", f"about {track['speed'].quantile(0.99) * 3.6:.0f} km/h")]
    yy = 190
    for label, value in rows:
        texts.add((x, yy), label, "small", MUTED)
        texts.add((x, yy + 28), value, "head", WHITE)
        yy += 82
    texts.add((x, yy), "TIME AT EACH PACE", "small", MUTED)
    yy += 34
    known = track["speed"].notna().sum()
    for label, a, b in BANDS:
        share = ((track["speed"] >= a) & (track["speed"] < b)).sum() / max(1, known)
        cv2.rectangle(img, (x, yy + 6), (x + int(300 * share), yy + 24), GOLD, -1)
        texts.add((x + 312, yy + 15), f"{100 * share:.0f}%  {label}", "small", WHITE, "lm")
        yy += 36
    yy += 22
    texts.add((x, yy), f"RUNS  ({len(run_table)} over {RUN_SPEED * 3.6:.0f} km/h)", "small", MUTED)
    yy += 34
    for kind, c in RUN_C.items():
        sel = run_table[run_table["kind"] == kind]
        cv2.rectangle(img, (x, yy + 4), (x + 8, yy + 26), c, -1)
        extra = f", {sel['length_m'].mean():.0f} m on average" if len(sel) else ""
        texts.add((x + 20, yy + 15), f"{len(sel)}  {kind}{extra}", "small", WHITE, "lm")
        yy += 36
    yy += 22
    texts.add((x, yy), f"ON THE BALL  ({len(moments)} moments found)", "small", MUTED)
    yy += 34
    line = "   ".join(f"{i}: {a / fps:.0f} s" for i, (a, b) in enumerate(moments, 1))
    texts.add((x, yy), line or "none found", "small", WHITE)
    texts.add((x, yy + 34), "Whether each pass reached a team-mate cannot be", "small", TURN_C)
    texts.add((x, yy + 62), "read from this footage: watch reel.mp4 to judge.", "small", TURN_C)
    cv2.imwrite(target, texts.flush(img))
    return target


# ------------------------------------------------------------------ teams and options

FREE_SPACE_M = 3.0     # no opponent this close: the teammate has room to receive
LANE_M = 1.5           # an opponent this close to the line of the pass blocks it
OPTION_RANGE_M = (3.0, 30.0)
BYSTANDER_M = 7.0      # closer to the camera than this: someone watching from the line


def pink_bib(top: np.ndarray) -> np.ndarray:
    """Is this top (median L, a, b as OpenCV stores them) a pink bib? Red tops
    have more yellow in them (b), white ones less red (a), blue ones less yellow."""
    top = np.atleast_2d(top)
    return (top[:, 1] >= 136) & (top[:, 2] >= 118) & (top[:, 2] <= 148) & (top[:, 0] >= 160)


def scene(people: pd.DataFrame, yaw: np.ndarray, width: int, frame_height: int,
          height_m: float, zoom: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Everyone's estimated ground position and side: 1 opponent (pink bib),
    0 own team, -1 not counted (cut off by the picture or watching from the line)."""
    focal = FOCAL_PX_AT_1920 * zoom * width / 1920
    tall = (people["y1"] - people["y0"]).groupby(people["track_id"]).transform(
        lambda v: v.rolling(9, center=True, min_periods=1).median()).to_numpy()
    mid = ((people["x0"] + people["x1"]) / 2).to_numpy()
    off = np.arctan((mid - width / 2) / focal)
    depth = focal * height_m / np.maximum(8.0, tall)
    ang = yaw[np.minimum(people["frame"].to_numpy(), len(yaw) - 1)] + off
    xy = np.column_stack([depth / np.cos(off) * np.sin(ang), depth / np.cos(off) * np.cos(ang)])
    top = people.groupby("track_id")[["c0", "c1", "c2"]].transform("median").to_numpy()
    side = pink_bib(top).astype(int)
    side[(people["y1"].to_numpy() >= frame_height - 6) | (depth < BYSTANDER_M)] = -1
    return xy, side


def options(me: np.ndarray, own: np.ndarray, opp: np.ndarray,
            attack: np.ndarray | None = None) -> tuple[list[dict], float | None]:
    """For each teammate: how far, how much room, whether the pass is open, and
    how far up the pitch (when the attacking direction is known). Also how close
    the nearest opponent is to the player."""
    out = []
    for q in own:
        line = q - me
        dist = float(np.linalg.norm(line))
        space = float(np.hypot(*(opp - q).T).min()) if len(opp) else 99.0
        lane = 99.0
        if len(opp) and dist > 0:
            t = np.clip((opp - me) @ line / dist ** 2, 0, 1)
            lane = float(np.hypot(*(opp - (me + t[:, None] * line)).T)[(t > 0.1)].min(initial=99.0))
        ahead = float(line @ attack) if attack is not None else None
        out.append({"dist_m": round(dist, 1), "space_m": round(min(space, 99.0), 1),
                    "ahead_m": None if ahead is None else round(ahead, 1),
                    "free": bool(OPTION_RANGE_M[0] <= dist <= OPTION_RANGE_M[1]
                                 and space >= FREE_SPACE_M and lane >= LANE_M)})
    pressure = float(np.hypot(*(opp - me).T).min()) if len(opp) else None
    return out, pressure
