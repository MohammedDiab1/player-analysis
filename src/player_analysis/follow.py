"""Mark one player in any video and follow them. No pitch markings needed.

Works on phone footage, training sessions, any camera: people are found and
followed in the picture itself, and the player you click is kept by position
and by the colour of their top.

    player-analysis follow --source clip.mov --dir out/clip --pick
    player-analysis follow --source clip.mov --dir out/clip --at 12.5,640,360

In the window: space plays/pauses, click marks the player (click again at other
moments to help where the player was lost), U undoes, Enter confirms.

Writes <dir>/people.csv (reused on later runs), <dir>/marks.json and
<dir>/follow.mp4.
"""

import argparse
import json
import os
import subprocess

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

from . import paths
from .player import spotlight
from .render import GOLD, MUTED, PANEL, WHITE, Texts, panel, ring
from .tracking import KitColours

FEATS = [f"c{i}" for i in range(12)]
# top (median, spread) then legs; lightness counts less than colour
COLOUR_W = np.array([0.5, 1, 1, 0.3, 0.6, 0.6, 0.3, 0.6, 0.6, 0.5, 1, 1])


def appearance(crop: np.ndarray) -> np.ndarray:
    """Colour of the top and of the shorts/legs, with the grass removed."""
    h, w = crop.shape[:2]
    legs = crop[int(h * 0.52):max(int(h * 0.8), int(h * 0.52) + 1),
                int(w * 0.25):max(int(w * 0.75), int(w * 0.25) + 1)]
    hsv = cv2.cvtColor(legs, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(legs, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    grass = (hsv[:, 0] > 25) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)
    if (~grass).sum() >= 6:
        lab = lab[~grass]
    return np.concatenate([KitColours.feature(crop), np.median(lab, axis=0)])
COLOUR_LIMIT = 30.0   # weighted colour distance beyond which it is another top
WRONG_RUN_S = 0.5     # the wrong colour for this long: the tracker hopped to someone else
BRIDGE_FRAMES = 6     # a track may vanish this long and still be the same track
MAX_LOST_S = 4.0      # after this long without the player, stop until the next mark
BAN_S = 2.0


# ------------------------------------------------------------------ people

def true_fps(source: str) -> float:
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return float(fps)


def find_people(source: str, device: str, model_name: str, target: str,
                progress=None) -> pd.DataFrame:
    """Every person in every frame, with a track number and the colour of their top."""
    model = YOLO(str(paths.MODELS / model_name)).to(device=device)
    info = sv.VideoInfo.from_video_path(source)
    tracker = sv.ByteTrack(minimum_consecutive_frames=2, frame_rate=int(round(info.fps)),
                           lost_track_buffer=int(info.fps))
    rows = []
    frames = sv.get_video_frames_generator(source)
    for i, frame in enumerate(tqdm(frames, total=info.total_frames, desc="finding people")):
        det = sv.Detections.from_ultralytics(
            model(frame, imgsz=1280, conf=0.2, classes=[0], verbose=False)[0])
        det = tracker.update_with_detections(det)
        if progress and i % 15 == 0:
            progress(i / max(1, info.total_frames))
        for box, tid, conf in zip(det.xyxy, det.tracker_id, det.confidence):
            crop = sv.crop_image(frame, box)
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 4:
                continue
            rows.append((i, int(tid), *box.round(1), float(conf), *appearance(crop)))
    df = pd.DataFrame(rows, columns=["frame", "track_id", "x0", "y0", "x1", "y1", "conf", *FEATS])
    df.to_csv(target, index=False, float_format="%.2f")
    return df


# ------------------------------------------------------------------ following

def colour_gap(a, b) -> float:
    return float(np.linalg.norm((np.asarray(a, float) - np.asarray(b, float)) * COLOUR_W))


class People:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.feat = self.df[FEATS].to_numpy(float)
        self.box = self.df[["x0", "y0", "x1", "y1"]].to_numpy(float)
        self.tid = self.df["track_id"].to_numpy(int)
        self.rows_at = self.df.groupby("frame").indices
        self.row_of = {(f, t): i for i, (f, t) in
                       enumerate(zip(self.df["frame"].to_numpy(int), self.tid))}
        self.frames = int(self.df["frame"].max()) + 1 if len(self.df) else 0

    def at(self, frame: int, x: float, y: float):
        """Row of the person under (or nearest to) a point of the picture."""
        idx = self.rows_at.get(frame)
        if idx is None:
            return None
        b = self.box[idx]
        dx = np.maximum(0, np.maximum(b[:, 0] - x, x - b[:, 2]))
        dy = np.maximum(0, np.maximum(b[:, 1] - y, y - b[:, 3]))
        d = np.hypot(dx, dy)
        height = b[:, 3] - b[:, 1]
        j = int(np.argmin(d + 0.001 * height))
        return int(idx[j]) if d[j] <= max(20.0, 0.5 * height[j]) else None


def chain(people: People, start_row: int, step: int, fps: float) -> dict:
    """Follow the marked person forwards (step 1) or backwards (step -1).
    Returns {frame: row}."""
    start_frame = int(people.df.at[start_row, "frame"])
    cur = int(people.tid[start_row])
    # what the player looks like: their own track around the moment they were marked
    near = [people.row_of.get((start_frame + k, cur)) for k in range(-int(fps / 2), int(fps / 2))]
    ref = np.median([people.feat[r] for r in near if r is not None], axis=0)
    out, wrong = {}, 0
    last_row, last_frame = start_row, start_frame
    banned = {}
    wrong_run = max(2, int(WRONG_RUN_S * fps))
    f = start_frame
    while 0 <= f < people.frames:
        row = people.row_of.get((f, cur)) if cur is not None else None
        if row is not None:
            gap_c = colour_gap(people.feat[row], ref)
            wrong = wrong + 1 if gap_c > COLOUR_LIMIT else 0
            if gap_c <= 1.3 * COLOUR_LIMIT:  # clearly another outfit: do not show it
                out[f] = row
            if wrong >= wrong_run:  # it has been someone else for a while: undo and search
                for k in range(wrong_run):
                    out.pop(f - step * k, None)
                f -= step * (wrong_run - 1)
                banned[cur] = f + step * int(BAN_S * fps)
                cur, wrong = None, 0
                continue
            last_row, last_frame = row, f
            f += step
            continue
        if cur is not None and abs(f - last_frame) <= BRIDGE_FRAMES:
            f += step
            continue
        cur = None
        gap = abs(f - last_frame) / fps
        idx = people.rows_at.get(f)
        best, best_score = None, 1e9
        if gap > MAX_LOST_S:
            # lost for a while: position says nothing any more, so take only someone
            # whose outfit matches closely for the next half second
            for r in (idx if idx is not None else []):
                t = int(people.tid[r])
                if colour_gap(people.feat[r], ref) > 0.6 * COLOUR_LIMIT:
                    continue
                ahead = [people.row_of.get((f + step * k, t)) for k in range(wrong_run)]
                ahead = [people.feat[a] for a in ahead if a is not None]
                if len(ahead) < 0.8 * wrong_run:
                    continue
                score = float(np.median([colour_gap(a, ref) for a in ahead]))
                if score <= 0.6 * COLOUR_LIMIT and score < best_score:
                    best, best_score = r, score
        elif idx is not None:
            lb = people.box[last_row]
            lh = max(12.0, lb[3] - lb[1])
            lc = np.array([(lb[0] + lb[2]) / 2, lb[3]])
            reach = (1.5 + 5.0 * gap) * lh
            for r in idx:
                t = int(people.tid[r])
                if t in banned and (banned[t] - f) * step > 0:
                    continue
                b = people.box[r]
                h = b[3] - b[1]
                if not 0.5 < h / lh < 2.0:
                    continue
                far = np.hypot((b[0] + b[2]) / 2 - lc[0], b[3] - lc[1])
                col = colour_gap(people.feat[r], ref)
                if far > reach or col > 0.8 * COLOUR_LIMIT:
                    continue
                score = col / COLOUR_LIMIT + 0.5 * far / reach
                if score < best_score:
                    best, best_score = r, score
        if best is not None:
            cur = int(people.tid[best])
            continue
        f += step
    return out


def follow(people: People, marks: list, fps: float) -> dict:
    """Join the paths from every mark; where two disagree, the nearer mark wins."""
    owner, path = {}, {}
    for m in marks:
        for step in (1, -1):
            for f, row in chain(people, m["row"], step, fps).items():
                d = abs(f - m["frame"])
                if f not in owner or d < owner[f]:
                    owner[f], path[f] = d, row
    return path


# ------------------------------------------------------------------ choosing

def pick(source: str, people: People, fps: float, start: list) -> list:
    win = "Space: play/pause   Click: mark the player   U: undo   Enter: done   Esc: cancel"
    cap = cv2.VideoCapture(source)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total = max(1, people.frames)
    view = min(1.0, 1280 / W)
    state = {"frame": 0, "dirty": True, "play": True, "marks": list(start), "path": {}}
    if state["marks"]:
        state["path"] = follow(people, state["marks"], fps)

    def on_time(v):
        state.update(frame=v, dirty=True)

    def on_click(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        state["play"] = False
        row = people.at(state["frame"], x / view, y / view)
        if row is not None:
            state["marks"].append({"frame": state["frame"], "row": row})
            state["path"] = follow(people, state["marks"], fps)
            state["dirty"] = True

    cv2.namedWindow(win)
    cv2.createTrackbar("frame", win, 0, total - 1, on_time)
    cv2.setMouseCallback(win, on_click)
    ok_exit = False
    while True:
        if state["dirty"]:
            f = state["frame"]
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if ok:
                idx = people.rows_at.get(f, [])
                chosen = state["path"].get(f)
                for r in idx:
                    b = people.box[r].astype(int)
                    if r == chosen:
                        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), GOLD, 4, cv2.LINE_AA)
                    else:
                        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (200, 200, 200), 1)
                found = len(state["path"])
                note = (f"marks: {len(state['marks'])}   followed in {found} of {total} frames"
                        if state["marks"] else "click the player you want to follow")
                cv2.rectangle(img, (0, img.shape[0] - 70), (img.shape[1], img.shape[0]),
                              PANEL, -1)
                cv2.putText(img, note, (30, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, GOLD, 3, cv2.LINE_AA)
                cv2.imshow(win, cv2.resize(img, None, fx=view, fy=view))
            state["dirty"] = False
        key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
        if key == 32:
            state["play"] = not state["play"]
        elif key in (ord("u"), ord("U")) and state["marks"]:
            state["marks"].pop()
            state["path"] = follow(people, state["marks"], fps) if state["marks"] else {}
            state["dirty"] = True
        elif key in (13, 10) and state["marks"]:
            ok_exit = True
            break
        elif key == 27:
            break
        if state["play"]:
            state.update(frame=(state["frame"] + 1) % total, dirty=True)
            cv2.setTrackbarPos("frame", win, state["frame"])
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if not ok_exit:
        raise SystemExit("cancelled")
    return state["marks"]


# ------------------------------------------------------------------ video

def render(source: str, people: People, path: dict, name: str, target: str) -> str:
    info = sv.VideoInfo.from_video_path(source)
    H, W = info.height, info.width
    px = lambda n: max(1, int(n * H / 1080))  # noqa: E731
    texts = Texts(H / 1080)
    raw = target + ".raw.mp4"
    sink = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (W, H))
    trail = []
    seen = 0
    frames = sv.get_video_frames_generator(source)
    for f, frame in enumerate(tqdm(frames, total=info.total_frames, desc="video")):
        row = path.get(f)
        img = frame
        if row is not None:
            seen += 1
            b = people.box[row]
            h = max(10.0, b[3] - b[1])
            foot = (int((b[0] + b[2]) / 2), int(b[3]))
            img = spotlight(frame, (foot[0], int(b[3] - h / 2)), int(max(60, h * 1.6)))
            trail = [(g, p) for g, p in trail if f - g <= 1.5 * info.fps] + [(f, foot)]
            for (_, a), (_, c) in zip(trail, trail[1:]):
                if np.hypot(a[0] - c[0], a[1] - c[1]) < 0.1 * H:
                    cv2.line(img, a, c, GOLD, px(4), cv2.LINE_AA)
            k = max(0.35, h / (H * 0.11))
            ring(img, foot, k, GOLD, px, 4)
            tip = (foot[0], int(b[1]) - px(10))
            tri = np.array([tip, (tip[0] - px(13), tip[1] - px(22)),
                            (tip[0] + px(13), tip[1] - px(22))], np.int32)
            cv2.fillPoly(img, [tri], GOLD, cv2.LINE_AA)
            tw = texts.width(name, "small") + px(24)
            top = max(px(4), tip[1] - px(22) - px(38))
            panel(img, (tip[0] - tw // 2, top), (tip[0] + tw // 2, top + px(34)), px(8),
                  PANEL, 0.9)
            texts.add((tip[0], top + px(17)), name, "small", GOLD, "mm")
        else:
            img = frame.copy()
            trail = []
        panel(img, (px(28), px(28)), (px(388), px(124)), px(16), PANEL, 0.85)
        texts.add((px(48), px(40)), "PLAYER FOCUS", "tag", MUTED)
        texts.add((px(48), px(60)), name, "head", WHITE)
        texts.add((px(368), px(92)), "IN VIEW" if row is not None else "NOT FOUND", "tag",
                  GOLD if row is not None else MUTED, "ra")
        sink.write(texts.flush(img))
    sink.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-c:v", "h264_videotoolbox",
                    "-b:v", "10M", "-pix_fmt", "yuv420p", target], check=True)
    os.remove(raw)
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(prog="player-analysis follow")
    ap.add_argument("--source", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pick", action="store_true", help="mark the player by clicking")
    ap.add_argument("--at", action="append", default=[],
                    help="TIME,X,Y: mark the player at that point (repeatable)")
    ap.add_argument("--name", default="PLAYER")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--person-model", default="yolo11m.pt")
    ap.add_argument("--report", action="store_true",
                    help="also estimate movement (heat map, runs) and find moments on the ball")
    ap.add_argument("--height", type=float, default=1.45, help="the player's height in metres")
    ap.add_argument("--people-only", action="store_true", help="only find people, then stop")
    a = ap.parse_args(argv)

    os.makedirs(a.dir, exist_ok=True)
    cache = os.path.join(a.dir, "people.csv")
    df = pd.read_csv(cache) if os.path.exists(cache) else \
        find_people(a.source, a.device, a.person_model, cache)
    if a.people_only:
        print(f"{len(df)} detections, {df['track_id'].nunique()} tracks -> {cache}")
        return
    people = People(df)
    fps = true_fps(a.source)

    marks_path = os.path.join(a.dir, "marks.json")
    marks = []
    for item in a.at:
        ts, x, y = (float(v) for v in item.split(","))
        row = people.at(int(ts * fps), x, y)
        if row is None:
            raise SystemExit(f"nobody at {item}")
        marks.append({"frame": int(ts * fps), "row": row})
    if a.pick:
        if not marks and os.path.exists(marks_path):  # carry on from earlier marks
            with open(marks_path) as f:
                marks = json.load(f)
        marks = pick(a.source, people, fps, marks)
    if not marks:
        if not os.path.exists(marks_path):
            raise SystemExit("mark the player with --pick or --at")
        with open(marks_path) as f:
            marks = json.load(f)
    with open(marks_path, "w") as f:
        json.dump(marks, f)

    path = follow(people, marks, fps)
    target = render(a.source, people, path, a.name, os.path.join(a.dir, "follow.mp4"))
    print(f"followed in {len(path)} of {people.frames} frames "
          f"({100 * len(path) / max(1, people.frames):.0f}%), {len(marks)} mark(s)")
    print(target)
    if a.report:
        analyse(a, people, path, fps, target)


def find_ball_near(source: str, people: People, path: dict, device: str,
                   progress=None) -> pd.DataFrame:
    """Look for a ball in a zoomed-in square around the player on every followed frame."""
    model = YOLO(str(paths.MODELS / "yolo11x.pt")).to(device=device)
    rows = []
    frames = sv.get_video_frames_generator(source)
    for f, frame in enumerate(tqdm(frames, total=people.frames, desc="looking for the ball")):
        if progress and f % 15 == 0:
            progress(f / max(1, people.frames))
        if f not in path:
            continue
        b = people.box[path[f]]
        h = max(30.0, b[3] - b[1])
        cx, cy, s = (b[0] + b[2]) / 2, b[3] - h * 0.3, int(max(160, h * 3.2))
        x0 = int(np.clip(cx - s / 2, 0, max(0, frame.shape[1] - s)))
        y0 = int(np.clip(cy - s / 2, 0, max(0, frame.shape[0] - s)))
        found = model(frame[y0:y0 + s, x0:x0 + s], imgsz=640, classes=[32], conf=0.12,
                      verbose=False)[0].boxes
        for xy in found.xyxy.cpu().numpy():
            bx, by = (xy[0] + xy[2]) / 2 + x0, (xy[1] + xy[3]) / 2 + y0
            rows.append((f, bx, by, (xy[2] - xy[0]) / h, (bx - cx) / h, (by - b[3]) / h))
    return pd.DataFrame(rows, columns=["frame", "x", "y", "size", "dx", "dy"])


def analyse(a, people: People, path: dict, fps: float, video: str | None,
            progress=None) -> None:
    from . import sideline

    info = sv.VideoInfo.from_video_path(a.source)
    marks_tag = f"{len(path)}_{sum(path) % 100000}"
    cam_path = os.path.join(a.dir, "camera.csv")
    if os.path.exists(cam_path):
        cam = pd.read_csv(cam_path)
    else:
        cam = sideline.camera_motion(a.source, people.frames)
        cam.to_csv(cam_path, index=False, float_format="%.2f")
    ball_path = os.path.join(a.dir, f"ball_near_{marks_tag}.csv")
    if os.path.exists(ball_path):
        ball = pd.read_csv(ball_path)
    else:
        ball = find_ball_near(a.source, people, path, a.device, progress)
        ball.to_csv(ball_path, index=False, float_format="%.2f")

    boxes = {f: people.box[r] for f, r in path.items()}
    track = sideline.ground_track(boxes, cam, info.width, fps, a.height)
    run_table = sideline.runs(track, fps, sideline.pitch_axis(track))
    moments = sideline.ball_moments(ball, fps)
    run_table.round(2).to_csv(os.path.join(a.dir, "runs.csv"), index=False)
    pd.DataFrame([{"moment": i, "start_s": s / fps, "end_s": e / fps}
                  for i, (s, e) in enumerate(moments, 1)]).to_csv(
        os.path.join(a.dir, "on_ball.csv"), index=False, float_format="%.1f")
    out = sideline.report(os.path.join(a.dir, "report.png"), a.name, track, run_table,
                          moments, fps, people.frames / fps)
    print(out)
    if moments and video:
        spans = [(max(0, s / fps - 2.5), e / fps + 3.0) for s, e in moments]
        pick_t = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in spans)
        reel = os.path.join(a.dir, "reel.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vf",
                        f"select='{pick_t}',setpts=N/FRAME_RATE/TB", "-an", "-c:v",
                        "h264_videotoolbox", "-b:v", "10M", reel], check=True)
        print(reel)
    print(f"distance about {track['step'].sum():.0f} m, {len(run_table)} runs, "
          f"{len(moments)} moments on the ball")
    print(run_table["kind"].value_counts().to_string() if len(run_table) else "no runs")


if __name__ == "__main__":
    main()
