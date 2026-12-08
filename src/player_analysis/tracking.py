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


def extract_generic(source: str, device: str, max_frames: int | None,
                    pitch: tuple[float, float]) -> pd.DataFrame:
    """For footage the broadcast-trained player model does not handle (youth,
    small-sided, closer cameras): a general person detector, kept to people
    standing on the pitch, and a team split that sets the referee and keepers
    aside. Positions are scaled to the real pitch size."""
    person_model = YOLO(str(paths.PERSON_MODEL)).to(device=device)
    pitch_model = YOLO(paths.require(paths.PITCH_MODEL)).to(device=device)
    ball_model = YOLO(paths.require(paths.BALL_MODEL)).to(device=device)
    info = sv.VideoInfo.from_video_path(source)
    total = min(info.total_frames, max_frames or info.total_frames)
    sx, sy = pitch[0] * 100 / CONFIG.length, pitch[1] * 100 / CONFIG.width
    state = {"t": None, "age": 10 ** 9}

    def view(frame):
        """Fresh pitch mapping, plus the last good one for deciding who is on
        the pitch while the fresh one is missing."""
        t = pitch_transformer(
            sv.KeyPoints.from_ultralytics(pitch_model(frame, verbose=False)[0]))
        if t is not None:
            state.update(t=t, age=0)
        else:
            state["age"] += 1
        return t, (state["t"] if state["age"] <= info.fps else None)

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

    crops = []
    for frame in tqdm(sv.get_video_frames_generator(source, stride=10, end=total),
                      desc="fitting teams"):
        _, gate = view(frame)
        crops += [c for c in get_crops(frame, detect(frame, gate)[0]) if c.size]
    kits = KitColours()
    kits.fit(crops)

    def ball_callback(image_slice: np.ndarray) -> sv.Detections:
        return sv.Detections.from_ultralytics(
            ball_model(image_slice, imgsz=640, verbose=False)[0])

    slicer = sv.InferenceSlicer(callback=ball_callback, slice_wh=(640, 640),
                                overlap_filter=sv.OverlapFilter.NONE)
    ball_tracker = BallTracker(buffer_size=20)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    state.update(t=None, age=10 ** 9)

    rows = []
    frames = sv.get_video_frames_generator(source, end=total)
    for i, frame in enumerate(tqdm(frames, total=total, desc="tracking")):
        t, gate = view(frame)

        def to_pitch(px: np.ndarray) -> np.ndarray:
            if t is None or len(px) == 0:
                return np.full((len(px), 2), np.nan)
            return t.transform_points(px) * np.array([sx, sy]) / 100.0

        people, coco_balls = detect(frame, gate)
        people = tracker.update_with_detections(people)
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

        balls = slicer(frame).with_nms(threshold=0.1)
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

    df = pd.DataFrame(rows, columns=[
        "frame", "kind", "track_id", "team", "x_m", "y_m", "px_x", "px_y",
        "confidence",
    ])
    df["interpolated"] = False
    # a track that is mostly "other" (referee, keeper) stays out of the teams
    people = df["kind"] == "player"
    voted = df[people].groupby("track_id")["team"].agg(lambda s: s.mode().iloc[0])
    df.loc[people, "team"] = df.loc[people, "track_id"].map(voted).astype(int)
    df.loc[people & (df["team"] < 0), "kind"] = "referee"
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
    a = ap.parse_args(argv)
    pitch = tuple(float(v) for v in a.pitch.lower().split("x"))
    PITCH[:] = pitch

    os.makedirs(a.out_dir, exist_ok=True)
    fps = sv.VideoInfo.from_video_path(a.source).fps
    limit = int(a.max_seconds * fps) if a.max_seconds else None
    if a.detector == "generic":
        df = extract_generic(a.source, a.device, limit, pitch)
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
