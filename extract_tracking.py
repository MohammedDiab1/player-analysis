"""Extract player and ball positions from a match video into a CSV.

Output is one row per object per frame, in pitch metres (origin = top-left
corner of the radar view, x along the length 0-120, y along the width 0-70).

    python extract_tracking.py --source clip.mp4 --out-dir out/clip --video
"""

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
SOCCER_DIR = os.path.join(ROOT, "sports", "examples", "soccer")
sys.path.insert(0, SOCCER_DIR)

from main import (  # noqa: E402  (upstream example script)
    BALL_DETECTION_MODEL_PATH,
    CONFIG,
    GOALKEEPER_CLASS_ID,
    PITCH_DETECTION_MODEL_PATH,
    PLAYER_CLASS_ID,
    PLAYER_DETECTION_MODEL_PATH,
    REFEREE_CLASS_ID,
    get_crops,
    resolve_goalkeepers_team_id,
)
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch  # noqa: E402
from sports.common.ball import BallTracker  # noqa: E402
from sports.common.team import TeamClassifier  # noqa: E402
from sports.common.view import ViewTransformer  # noqa: E402

VERTICES = np.array(CONFIG.vertices, dtype=np.float32)
KEYPOINT_CONFIDENCE = 0.5
BALL_MAX_GAP = 12  # frames; shorter gaps in ball detection are interpolated
TEAM_FIT_STRIDE = 30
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
    player_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    pitch_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    ball_model = YOLO(BALL_DETECTION_MODEL_PATH).to(device=device)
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
                            xy=np.array([[r.x_m * 100, r.y_m * 100]]),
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
    on_pitch = df["x_m"].between(-2, 122) & df["y_m"].between(-2, 72)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--video", action="store_true", help="also write a check video")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    fps = sv.VideoInfo.from_video_path(a.source).fps
    df = extract(a.source, a.device, int(a.max_seconds * fps) if a.max_seconds else None)
    df.to_csv(os.path.join(a.out_dir, "tracking.csv"), index=False, float_format="%.3f")
    summary = summarise(df, int(df["frame"].max()) + 1)
    with open(os.path.join(a.out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    if a.video:
        render(a.source, df, os.path.join(a.out_dir, "check.mp4"))
