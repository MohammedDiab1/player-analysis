"""Extract player and ball positions from a match video into a CSV.

Output is one row per object per frame, in pitch metres (origin = top-left
corner of the radar view, x along the length 0-120, y along the width 0-70).

    player-analysis track --source clip.mp4 --out-dir out/clip --video
"""

import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.common.ball import BallTracker
from sports.common.team import TeamClassifier
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration
from tqdm import tqdm
from ultralytics import YOLO

from . import paths

CONFIG = SoccerPitchConfiguration()
# class ids of the roboflow/sports player-detection model
BALL_CLASS_ID, GOALKEEPER_CLASS_ID, PLAYER_CLASS_ID, REFEREE_CLASS_ID = 0, 1, 2, 3


def get_crops(frame: np.ndarray, detections: sv.Detections) -> list[np.ndarray]:
    return [sv.crop_image(frame, xyxy) for xyxy in detections.xyxy]


def resolve_goalkeepers_team_id(players, players_team_id, goalkeepers) -> np.ndarray:
    """A goalkeeper belongs to the team whose players are, on average, nearer.
    (From the roboflow/sports soccer example, MIT licence.)"""
    if len(goalkeepers) == 0:
        return np.array([], dtype=int)
    keepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    centre_0 = players_xy[players_team_id == 0].mean(axis=0)
    centre_1 = players_xy[players_team_id == 1].mean(axis=0)
    return np.array([
        0 if np.linalg.norm(xy - centre_0) < np.linalg.norm(xy - centre_1) else 1
        for xy in keepers_xy
    ])


VERTICES = np.array(CONFIG.vertices, dtype=np.float32)
KEYPOINT_CONFIDENCE = 0.5
BALL_MAX_GAP = 12  # frames; shorter gaps in ball detection are interpolated
TEAM_FIT_STRIDE = 30
PITCH = [120.0, 70.0]  # real pitch size in metres; set from --pitch
KIND = {GOALKEEPER_CLASS_ID: "goalkeeper", PLAYER_CLASS_ID: "player",
        REFEREE_CLASS_ID: "referee"}
COLORS = {0: "#FF1493", 1: "#00BFFF", -1: "#FFD700"}


def pitch_transformer(keypoints: sv.KeyPoints):
    """Homography image px -> pitch cm, or None if the pitch is not visible enough."""
    if keypoints.xy is None or len(keypoints.xy) == 0:
        return None
    mask = keypoints.confidence[0] > KEYPOINT_CONFIDENCE
    if mask.sum() < 4:
        return None
    try:
        return ViewTransformer(source=keypoints.xy[0][mask], target=VERTICES[mask])
    except ValueError:
        return None


def extract(source: str, device: str, max_frames: int | None) -> pd.DataFrame:
    player_model = YOLO(paths.require(paths.PLAYER_MODEL)).to(device=device)
    pitch_model = YOLO(paths.require(paths.PITCH_MODEL)).to(device=device)
    ball_model = YOLO(paths.require(paths.BALL_MODEL)).to(device=device)
    info = sv.VideoInfo.from_video_path(source)
    total = min(info.total_frames, max_frames or info.total_frames)

    crops = []
    for frame in tqdm(
        sv.get_video_frames_generator(source, stride=TEAM_FIT_STRIDE, end=total),
        desc="fitting teams",
    ):
        det = sv.Detections.from_ultralytics(
            player_model(frame, imgsz=1280, verbose=False)[0]
        )
        crops += get_crops(frame, det[det.class_id == PLAYER_CLASS_ID])
    team_classifier = TeamClassifier(device=device)
    team_classifier.fit(crops)

    def ball_callback(image_slice: np.ndarray) -> sv.Detections:
        return sv.Detections.from_ultralytics(
            ball_model(image_slice, imgsz=640, verbose=False)[0]
        )

    slicer = sv.InferenceSlicer(
        callback=ball_callback, overlap_filter=sv.OverlapFilter.NONE,
        slice_wh=(640, 640),
    )
    ball_tracker = BallTracker(buffer_size=20)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)

    rows = []
    frames = sv.get_video_frames_generator(source, end=total)
    for i, frame in enumerate(tqdm(frames, total=total, desc="tracking")):
        transformer = pitch_transformer(
            sv.KeyPoints.from_ultralytics(pitch_model(frame, verbose=False)[0])
        )

        def to_pitch(px: np.ndarray) -> np.ndarray:
            if transformer is None or len(px) == 0:
                return np.full((len(px), 2), np.nan)
            return transformer.transform_points(px) / 100.0  # cm -> m

        det = sv.Detections.from_ultralytics(
            player_model(frame, imgsz=1280, verbose=False)[0]
        )
        det = tracker.update_with_detections(det)
        players = det[det.class_id == PLAYER_CLASS_ID]
        p_crops = get_crops(frame, players)
        ok = np.array([c.size != 0 for c in p_crops], dtype=bool)
        players = players[ok]
        p_crops = [c for c in p_crops if c.size != 0]
        p_team = (
            np.asarray(team_classifier.predict(p_crops))
            if p_crops else np.array([], dtype=int)
        )
        keepers = det[det.class_id == GOALKEEPER_CLASS_ID]
        if np.any(p_team == 0) and np.any(p_team == 1):
            k_team = resolve_goalkeepers_team_id(players, p_team, keepers)
        else:
            k_team = np.full(len(keepers), -1)
        referees = det[det.class_id == REFEREE_CLASS_ID]

        for group, teams in (
            (players, p_team), (keepers, k_team),
            (referees, np.full(len(referees), -1)),
        ):
            px = group.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            xy = to_pitch(px)
            for j in range(len(group)):
                rows.append((
                    i, KIND[int(group.class_id[j])], int(group.tracker_id[j]),
                    int(teams[j]), xy[j, 0], xy[j, 1], px[j, 0], px[j, 1],
                    float(group.confidence[j]),
                ))

        ball = ball_tracker.update(slicer(frame).with_nms(threshold=0.1))
        if len(ball):
            px = ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            xy = to_pitch(px)
            rows.append((i, "ball", -1, -1, xy[0, 0], xy[0, 1], px[0, 0], px[0, 1],
                         float(ball.confidence[0])))

    df = pd.DataFrame(rows, columns=[
        "frame", "kind", "track_id", "team", "x_m", "y_m", "px_x", "px_y",
        "confidence",
    ])
    df["interpolated"] = False
    df = stabilise_teams(df)
    df = fill_ball_gaps(df, total)
    df.insert(1, "time_s", df["frame"] / info.fps)
    return df.sort_values(["frame", "kind", "track_id"]).reset_index(drop=True)


class KitColours:
    """Teams from shirt colour: the middle of each person's upper body with the
    grass removed, split into two groups. Anyone far from both groups' typical
    colour (referee, keepers) is set aside as -1."""

    OUTLIER = 2.2  # times the group's median distance from its centre

    def __init__(self):
        from sklearn.cluster import KMeans
        self.model = KMeans(n_clusters=2, n_init=10, random_state=0)
        self.limit = np.array([np.inf, np.inf])
        self.chroma = np.zeros(2)

    @staticmethod
    def feature(crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        body = crop[int(h * 0.15):max(int(h * 0.5), int(h * 0.15) + 1),
                    int(w * 0.25):max(int(w * 0.75), int(w * 0.25) + 1)]
        hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lab = cv2.cvtColor(body, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        grass = (hsv[:, 0] > 35) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)
        if (~grass).sum() >= 10:
            lab = lab[~grass]
        return np.concatenate([np.median(lab, axis=0),
                               np.percentile(lab, [20, 80], axis=0).ravel()])

    @staticmethod
    def _chroma(x):
        return np.hypot(x[:, 1] - 128, x[:, 2] - 128)

    def _assign(self, x):
        d = self.model.transform(x)
        label = d.argmin(axis=1)
        own = d[np.arange(len(x)), label]
        out = np.where(own <= self.limit[label], label, -1)
        # a dark, colourless shirt inside a colourful team's group is the referee
        grey = (self._chroma(x) < 0.45 * self.chroma[label]) & (x[:, 0] < 90)
        out[grey & (self.chroma[label] > 12)] = -1
        return out, label, own

    def fit(self, crops):
        x = np.array([self.feature(c) for c in crops])
        self.model.fit(x)
        _, label, own = self._assign(x)
        self.chroma = np.array([np.median(self._chroma(x[label == k])) for k in (0, 1)])
        self.limit = np.array([self.OUTLIER * np.median(own[label == k]) for k in (0, 1)])
        return self._assign(x)[0]

    def predict(self, crops):
        if not crops:
            return []
        return self._assign(np.array([self.feature(c) for c in crops]))[0].tolist()


CUT_DIFF = 28.0       # mean grey-level change that marks a camera cut
JUMP_SHARE = 0.12     # of frame height: further than this in one frame is another person
TEAM_RUN_S = 0.5      # a track must show the other kit this long to be split


def is_cut(prev_small, small) -> bool:
    return prev_small is not None and float(cv2.absdiff(prev_small, small).mean()) > CUT_DIFF


def split_tracks(df: pd.DataFrame, fps: float, height: int) -> pd.DataFrame:
    """Cut a track wherever it stops being the same person: the tracker hops
    to someone else (a jump in the picture) or the shirt changes colour and
    stays changed (it swapped two players who crossed)."""
    people = df["kind"] != "ball"
    next_id = int(df.loc[people, "track_id"].max()) + 1
    run = max(2, int(TEAM_RUN_S * fps))
    out = df.copy()
    for tid, g in df[people].sort_values("frame").groupby("track_id"):
        step = np.hypot(g["px_x"].diff(), g["px_y"].diff()) / g["frame"].diff().clip(lower=1)
        cut = (step > JUMP_SHARE * height).to_numpy().copy()
        obs = g["team"].to_numpy()
        seen, start = None, 0  # kit of the current piece
        for i in range(len(g) - run + 1):
            window = obs[i:i + run]
            if window[0] >= 0 and (window == window[0]).all():
                if seen is not None and window[0] != seen and i > start:
                    cut[i] = True
                    start = i
                seen = window[0]
        piece = np.cumsum(cut)
        for k in np.unique(piece)[1:]:
            out.loc[g.index[piece == k], "track_id"] = next_id
            next_id += 1
    return out


COLUMNS = ["frame", "kind", "track_id", "team", "x_m", "y_m", "px_x", "px_y", "confidence"]
CHUNK_IDS = 100_000   # track numbers reserved per chunk


def densify(df: pd.DataFrame, stride: int) -> pd.DataFrame:
    """After analysing every Nth frame, give people a position on the frames
    in between (straight line), so later steps see every frame."""
    if stride <= 1:
        return df
    num = ["x_m", "y_m", "px_x", "px_y"]
    people = df[df["kind"] != "ball"]
    out = [df[df["kind"] == "ball"]]
    for _, g in people.groupby("track_id"):
        g = g.drop_duplicates("frame").set_index("frame").sort_index()
        full = g.reindex(range(g.index.min(), g.index.max() + 1))
        missing = full["track_id"].isna()
        gap_len = missing.groupby((~missing).cumsum()).transform("sum")
        full[num] = full[num].interpolate(limit_area="inside")
        other = [c for c in full.columns if c not in num]
        full[other] = full[other].ffill()
        full.loc[missing, "interpolated"] = True
        full = full[~missing | (gap_len < stride)]
        out.append(full.reset_index().rename(columns={"index": "frame"}))
    out = pd.concat(out, ignore_index=True)
    for c in ("track_id", "team"):
        out[c] = out[c].astype(int)
    out["interpolated"] = out["interpolated"].astype(bool)
    return out


def extract_generic(source: str, device: str, max_frames: int | None,
                    pitch: tuple[float, float], out_dir: str, stride: int = 1,
                    person_model_name: str = "yolo11x.pt",
                    chunk_seconds: float = 60.0) -> pd.DataFrame:
    """For footage the broadcast-trained player model does not handle (youth,
    small-sided, closer cameras): a general person detector, kept to people
    standing on the pitch, and a team split that sets the referee and keepers
    aside. Positions are scaled to the real pitch size.

    The video is worked through in chunks saved under <out_dir>/chunks, so a
    run that stops can be started again and carries on where it left off.
    Frames where no pitch can be seen (close-ups, crowd) are skipped."""
    import pickle
    import time

    info = sv.VideoInfo.from_video_path(source)
    total = min(info.total_frames, max_frames or info.total_frames)
    chunk_dir = os.path.join(out_dir, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    settings = {"source": os.path.abspath(source), "stride": stride, "pitch": list(pitch),
                "person_model": person_model_name, "chunk_seconds": chunk_seconds}
    settings_path = os.path.join(chunk_dir, "settings.json")
    if os.path.exists(settings_path):
        with open(settings_path) as f:
            if json.load(f) != settings:
                raise SystemExit(f"{chunk_dir} holds chunks made with other settings; "
                                 "use a new --out-dir or remove that folder")
    else:
        with open(settings_path, "w") as f:
            json.dump(settings, f)

    person_model = YOLO(str(paths.MODELS / person_model_name)).to(device=device)
    pitch_model = YOLO(paths.require(paths.PITCH_MODEL)).to(device=device)
    ball_model = YOLO(paths.require(paths.BALL_MODEL)).to(device=device)
    sx, sy = pitch[0] * 100 / CONFIG.length, pitch[1] * 100 / CONFIG.width
    state = {"t": None, "age": 10 ** 9}
    keep_view = max(1, int(info.fps / stride))  # analysed frames a lost pitch view is kept

    def view(frame):
        """Fresh pitch mapping, plus the last good one for deciding who is on
        the pitch while the fresh one is missing."""
        t = pitch_transformer(
            sv.KeyPoints.from_ultralytics(pitch_model(frame, verbose=False)[0]))
        if t is not None:
            state.update(t=t, age=0)
        else:
            state["age"] += 1
        return t, (state["t"] if state["age"] <= keep_view else None)

    def on_pitch(px, t, margin=200.0):  # template cm
        if t is None or len(px) == 0:
            return np.zeros(len(px), dtype=bool)
        xy = t.transform_points(px)
        return ((xy[:, 0] > -margin) & (xy[:, 0] < CONFIG.length + margin)
                & (xy[:, 1] > -margin) & (xy[:, 1] < CONFIG.width + margin))

    def detect(frame, gate):
        det = sv.Detections.from_ultralytics(person_model(
            frame, imgsz=1280, conf=0.3, classes=[0, 32], verbose=False)[0])
        people, balls = det[det.class_id == 0], det[det.class_id == 32]
        people = people[on_pitch(
            people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), gate)]
        balls = balls[on_pitch(balls.get_anchors_coordinates(sv.Position.CENTER), gate)]
        return people, balls

    kits_path = os.path.join(chunk_dir, "kits.pkl")
    if os.path.exists(kits_path):
        with open(kits_path, "rb") as f:
            kits = pickle.load(f)
    else:
        crops = []
        fit_stride = max(10, total // 240)
        for frame in tqdm(sv.get_video_frames_generator(source, stride=fit_stride, end=total),
                          total=total // fit_stride, desc="fitting teams"):
            _, gate = view(frame)
            if gate is not None:
                crops += [c for c in get_crops(frame, detect(frame, gate)[0]) if c.size]
        kits = KitColours()
        kits.fit(crops)
        with open(kits_path, "wb") as f:
            pickle.dump(kits, f)

    def find_balls(frame) -> sv.Detections:
        # the whole picture at 1280 px: as many balls found as with 640 px tiles
        # on test footage, in under a third of the time
        return sv.Detections.from_ultralytics(
            ball_model(frame, imgsz=1280, verbose=False)[0])

    def run_chunk(k: int, first: int, last: int) -> pd.DataFrame:
        ball_tracker = BallTracker(buffer_size=20)
        tracker = sv.ByteTrack(minimum_consecutive_frames=3,
                               frame_rate=max(1, int(info.fps / stride)))
        state.update(t=None, age=10 ** 9)
        rows = []
        prev_small, id_base = None, k * CHUNK_IDS
        id_top = id_base
        frames = sv.get_video_frames_generator(source, start=first, end=last, stride=stride)
        for n, frame in enumerate(frames):
            i = first + n * stride
            small = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY)
            if is_cut(prev_small, small):  # new camera: nobody carries over
                tracker.reset()
                id_base = id_top
                state.update(t=None, age=10 ** 9)
            prev_small = small
            t, gate = view(frame)
            if gate is None:  # no pitch in the picture: close-up, crowd, graphics
                continue

            def to_pitch(px: np.ndarray, t=t) -> np.ndarray:
                if t is None or len(px) == 0:
                    return np.full((len(px), 2), np.nan)
                return t.transform_points(px) * np.array([sx, sy]) / 100.0

            people, coco_balls = detect(frame, gate)
            people = tracker.update_with_detections(people)
            if len(people):
                people.tracker_id = people.tracker_id + id_base
                id_top = max(id_top, int(people.tracker_id.max()))
            p_crops = get_crops(frame, people)
            ok = np.array([c.size != 0 for c in p_crops], dtype=bool)
            people = people[ok]
            p_crops = [c for c in p_crops if c.size != 0]
            teams = kits.predict(p_crops)
            px = people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            xy = to_pitch(px)
            for j in range(len(people)):
                rows.append((i, "player", int(people.tracker_id[j]), teams[j],
                             xy[j, 0], xy[j, 1], px[j, 0], px[j, 1],
                             float(people.confidence[j])))

            balls = find_balls(frame).with_nms(threshold=0.1)
            balls = balls[on_pitch(balls.get_anchors_coordinates(sv.Position.CENTER), gate)]
            coco_balls.class_id = np.zeros(len(coco_balls), dtype=int)
            balls.class_id = np.zeros(len(balls), dtype=int)
            coco_balls.tracker_id = None
            ball = ball_tracker.update(sv.Detections.merge([balls, coco_balls]))
            if len(ball):
                px = ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                xy = to_pitch(px)
                rows.append((i, "ball", -1, -1, xy[0, 0], xy[0, 1], px[0, 0], px[0, 1],
                             float(ball.confidence[0])))
        return pd.DataFrame(rows, columns=COLUMNS)

    per_chunk = max(stride, int(chunk_seconds * info.fps) // stride * stride)
    starts = list(range(0, total, per_chunk))
    parts, began, done_s = [], time.time(), 0.0
    for k, first in enumerate(tqdm(starts, desc="tracking (chunks)")):
        path = os.path.join(chunk_dir, f"{k:05d}.csv")
        if os.path.exists(path):
            parts.append(pd.read_csv(path))
            continue
        last = min(total, first + per_chunk)
        part = run_chunk(k, first, last)
        part.to_csv(path + ".tmp", index=False, float_format="%.3f")
        os.replace(path + ".tmp", path)
        parts.append(part)
        done_s += (last - first) / info.fps
    if done_s:
        print(f"speed: {(time.time() - began) / done_s:.1f} s of computing per second of video")

    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    df["interpolated"] = False
    df = split_tracks(df, info.fps, info.height)
    # a track that is mostly "other" (referee, keeper) stays out of the teams
    people = df["kind"] == "player"
    voted = df[people].groupby("track_id")["team"].agg(lambda s: s.mode().iloc[0])
    df.loc[people, "team"] = df.loc[people, "track_id"].map(voted).astype(int)
    df.loc[people & (df["team"] < 0), "kind"] = "referee"
    df = densify(df, stride)
    df = fill_ball_gaps(df, total)
    df.insert(1, "time_s", df["frame"] / info.fps)
    return df.sort_values(["frame", "kind", "track_id"]).reset_index(drop=True)


def stabilise_teams(df: pd.DataFrame) -> pd.DataFrame:
    """One team per track: the per-frame classifier flickers, so take the majority."""
    people = df["kind"].isin(["player", "goalkeeper"])
    voted = df[people & (df["team"] >= 0)].groupby("track_id")["team"].agg(
        lambda s: s.mode().iloc[0]
    )
    df.loc[people, "team"] = (
        df.loc[people, "track_id"].map(voted).fillna(-1).astype(int)
    )
    return df


def fill_ball_gaps(df: pd.DataFrame, total: int) -> pd.DataFrame:
    """Linearly interpolate the ball across short detection gaps."""
    ball = df[df["kind"] == "ball"].set_index("frame")
    if ball.empty:
        return df
    cols = ["x_m", "y_m", "px_x", "px_y"]
    full = ball[cols].reindex(range(total))
    missing = full["px_x"].isna()
    filled = full.interpolate(limit=BALL_MAX_GAP, limit_area="inside")
    # drop partial fills of gaps longer than the limit
    gap_id = (~missing).cumsum()
    gap_len = missing.groupby(gap_id).transform("sum")
    new = filled[missing & (gap_len <= BALL_MAX_GAP) & filled["px_x"].notna()]
    extra = new.reset_index().assign(
        kind="ball", track_id=-1, team=-1, confidence=np.nan, interpolated=True
    )
    return pd.concat([df, extra[df.columns]], ignore_index=True)


def render(source: str, df: pd.DataFrame, target: str) -> None:
    """Check video drawn only from the CSV: frame markers + radar with the ball."""
    info = sv.VideoInfo.from_video_path(source)
    by_frame = dict(tuple(df.groupby("frame")))
    last = int(df["frame"].max())
    with sv.VideoSink(target, info) as sink:
        frames = sv.get_video_frames_generator(source, end=last + 1)
        for i, frame in enumerate(tqdm(frames, total=last + 1, desc="rendering")):
            rows = by_frame.get(i)
            radar = draw_pitch(config=CONFIG)
            if rows is not None:
                for r in rows.itertuples():
                    is_ball = r.kind == "ball"
                    hexc = "#FFFFFF" if is_ball else COLORS[r.team]
                    bgr = sv.Color.from_hex(hexc).as_bgr()
                    c = (int(r.px_x), int(r.px_y))
                    if is_ball:
                        cv2.circle(frame, c, 10, bgr, 2)
                    else:
                        cv2.ellipse(frame, c, (22, 8), 0, -45, 235, bgr, 2)
                        cv2.putText(frame, str(r.track_id), (c[0] - 10, c[1] + 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr, 2)
                    if not np.isnan(r.x_m):
                        radar = draw_points_on_pitch(
                            config=CONFIG,
                            xy=np.array([[r.x_m * 100 * CONFIG.length / (PITCH[0] * 100),
                                          r.y_m * 100 * CONFIG.width / (PITCH[1] * 100)]]),
                            face_color=sv.Color.from_hex(hexc),
                            radius=12 if is_ball else 20, pitch=radar,
                        )
            h, w, _ = frame.shape
            radar = sv.resize_image(radar, (w // 3, h // 3))
            rh, rw, _ = radar.shape
            frame[h - rh - 10:h - 10, 10:10 + rw] = radar
            sink.write_frame(frame)


def summarise(df: pd.DataFrame, total: int) -> str:
    ball = df[df["kind"] == "ball"]
    detected = (~ball["interpolated"]).sum()
    people = df[df["kind"].isin(["player", "goalkeeper"])]
    per_frame = people.groupby("frame").size()
    on_pitch = df["x_m"].between(-2, PITCH[0] + 2) & df["y_m"].between(-2, PITCH[1] + 2)
    lines = [
        f"frames: {total}",
        f"pitch mapped: {df[df['x_m'].notna()]['frame'].nunique()}/{total} frames",
        f"ball: detected {detected}/{total} ({detected / total:.0%}), "
        f"with interpolation {ball['frame'].nunique()}/{total} "
        f"({ball['frame'].nunique() / total:.0%})",
        f"players per frame: median {per_frame.median():.0f}, "
        f"min {per_frame.min()}, max {per_frame.max()}",
        f"player tracks: {people['track_id'].nunique()} "
        f"(median length {people.groupby('track_id').size().median():.0f} frames)",
        f"positions outside the pitch: {(~on_pitch & df['x_m'].notna()).sum()} "
        f"of {df['x_m'].notna().sum()}",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--video", action="store_true", help="also write a check video")
    ap.add_argument("--detector", choices=["broadcast", "generic"], default="broadcast",
                    help="generic: youth / small-sided / closer cameras")
    ap.add_argument("--pitch", default="120x70",
                    help="real pitch length x width in metres, e.g. 65x45")
    ap.add_argument("--stride", type=int, default=1,
                    help="generic: analyse every Nth frame; quicker, but the tracker "
                         "loses about a quarter of the players at 2")
    ap.add_argument("--person-model", default="yolo11x.pt",
                    help="generic: person detector; yolo11m.pt is faster, less exact")
    ap.add_argument("--fast", action="store_true",
                    help="generic: lighter person detector (yolo11m.pt), for long videos")
    ap.add_argument("--chunk-seconds", type=float, default=60.0,
                    help="generic: size of the pieces saved for resuming")
    a = ap.parse_args(argv)
    if a.fast:
        a.person_model = "yolo11m.pt"
    pitch = tuple(float(v) for v in a.pitch.lower().split("x"))
    PITCH[:] = pitch

    os.makedirs(a.out_dir, exist_ok=True)
    fps = sv.VideoInfo.from_video_path(a.source).fps
    limit = int(a.max_seconds * fps) if a.max_seconds else None
    if a.detector == "generic":
        df = extract_generic(a.source, a.device, limit, pitch, a.out_dir, a.stride,
                             a.person_model, a.chunk_seconds)
    else:
        df = extract(a.source, a.device, limit)
    with open(os.path.join(a.out_dir, "meta.json"), "w") as f:
        json.dump({"pitch": pitch, "detector": a.detector}, f)
    df.to_csv(os.path.join(a.out_dir, "tracking.csv"), index=False, float_format="%.3f")
    summary = summarise(df, int(df["frame"].max()) + 1)
    with open(os.path.join(a.out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    if a.video:
        render(a.source, df, os.path.join(a.out_dir, "check.mp4"))


if __name__ == "__main__":
    main()
