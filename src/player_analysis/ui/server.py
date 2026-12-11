"""Local web app: every video and its analysis in one place.

    player-analysis ui            # then open http://127.0.0.1:8765

Each video is a project folder under out/ holding project.json, a browser-
friendly copy of the video, the people found in it, the marks on the chosen
player, and the report. Nothing leaves this computer.
"""

import json
import os
import re
import subprocess
import threading
import traceback
import urllib.parse
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .. import camera, coach, follow, paths, sideline

OUT = Path(os.environ.get("PLAYER_ANALYSIS_OUT", paths.REPO / "out"))
STATIC = Path(__file__).parent / "static"
OUTCOMES = ["good pass", "bad pass", "lost ball", "dribble", "shot", "not a touch"]
DECISIONS = ["good decision", "better option"]
RESULTS = ["goal", "assist", "dangerous attack"]
FILES = {"proxy.mp4": "video/mp4"}

app = FastAPI(title="player-analysis")
_people: dict = {}
_jobs: dict = {}
_geometry: dict = {}
_paths: dict = {}
_scenes: dict = {}
_cameras: dict = {}
_work = threading.Lock()   # one heavy job at a time


# ------------------------------------------------------------------ storage

def folder(pid: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pid) or not (OUT / pid / "project.json").exists():
        raise HTTPException(404, "no such video")
    return OUT / pid


def read(path: Path, default):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default


def write(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def people_of(pid: str) -> follow.People:
    d = folder(pid)
    stamp = (d / "people.csv").stat().st_mtime
    if pid not in _people or _people[pid][0] != stamp:
        _people[pid] = (stamp, follow.People(pd.read_csv(d / "people.csv")))
    return _people[pid][1]


def path_of(pid: str) -> dict:
    d = folder(pid)
    marks = read(d / "marks.json", [])
    if not marks:
        return {}
    key = marks_key(marks)
    if pid not in _paths or _paths[pid][0] != key:
        _paths[pid] = (key, follow.follow(people_of(pid), marks,
                                          read(d / "project.json", {})["fps"]))
    return _paths[pid][1]


def options_at(pid: str, frame: int) -> dict:
    """Who is where at this moment: opponents (pink bibs), teammates, and which
    teammates look free for a pass from the followed player."""
    import numpy as np

    d = folder(pid)
    meta = read(d / "project.json", {})
    people = people_of(pid)
    if not (d / "camera.csv").exists():
        return {"people": [], "known": False}
    geo = geometry(pid)
    xy, side = scene_of(pid, geo)
    rows = list(people.rows_at.get(frame, []))
    mine = path_of(pid).get(frame)
    out = [{"box": [int(v) for v in people.box[r]],
            "side": "player" if r == mine else {1: "opponent", 0: "own", -1: "other"}[int(side[r])]}
           for r in rows]
    if mine is None:
        return {"people": out, "known": False}
    pitch, _ = marked_pitch(pid, geo)
    attack = pitch["axis"] if pitch and pitch["directed"] else None
    own = [i for i, r in enumerate(rows) if side[r] == 0 and r != mine]
    opp = [i for i, r in enumerate(rows) if side[r] == 1 and r != mine]
    # other groups train on the same field: keep the people in this game only
    if pitch:
        a = pitch["axis"]
        half = np.array([pitch["length"] / 2, pitch["width"] / 2]) + 4

        def inside(i):
            rel = xy[rows[i]] - pitch["centre"]
            return bool((np.abs([rel @ a, rel @ np.array([-a[1], a[0]])]) <= half).all())
        own, opp = [i for i in own if inside(i)], [i for i in opp if inside(i)]
    players = int(meta.get("format", 7))
    game = np.median(np.vstack([xy[[rows[i] for i in opp]].reshape(-1, 2), xy[[mine]]]), axis=0)

    def nearest(group, most):
        return sorted(group, key=lambda i: float(np.hypot(*(xy[rows[i]] - game))))[:most]
    own, opp = nearest(own, players - 1), nearest(opp, players)
    for i, q in enumerate(out):
        if q["side"] != "player" and i not in own and i not in opp:
            q["side"] = "other"
    opp = [rows[i] for i in opp]
    found, pressure = sideline.options(xy[mine], xy[[rows[i] for i in own]].reshape(-1, 2),
                                       xy[opp].reshape(-1, 2), attack)
    for i, o in zip(own, found):
        out[i].update(o)
    free = [o for o in found if o["free"]]
    return {"people": out, "known": True, "free": len(free), "teammates": len(found),
            "opponents": len(opp), "pressure_m": None if pressure is None else round(pressure, 1),
            "forward": sum(o["ahead_m"] is not None and o["ahead_m"] > 3 for o in free)
            if attack is not None else None}


def moment_options(pid: str, frame: int, fps: float) -> dict | None:
    """The picture around a moment on the ball: the most-seen count over half a second,
    since single frames miss people."""
    import numpy as np

    seen = [o for o in (options_at(pid, f) for f in range(frame - int(fps / 4),
                                                          frame + int(fps / 4) + 1, 2))
            if o["known"]]
    if not seen:
        return None
    best = max(seen, key=lambda o: o["teammates"] + o["opponents"])
    near = [o["pressure_m"] for o in seen if o["pressure_m"] is not None]
    return {"free": best["free"], "teammates": best["teammates"], "opponents": best["opponents"],
            "forward": best["forward"],
            "pressure_m": round(float(np.median(near)), 1) if near else None}


def figures(pid: str) -> dict:
    """The figures an assessment is written from."""
    d = folder(pid)
    meta = read(d / "project.json", {})
    board = read(d / "board.json", None)
    if not board or "movement" not in meta:
        raise HTTPException(400, "run the analysis first")
    moments = read(d / "moments.json", [])
    for m in moments:
        m["options"] = moment_options(pid, m["frame"], meta["fps"])
    return coach.facts(meta, board, moments)


def assessment_of(pid: str):
    """The saved assessment, marked stale when its figures have changed since."""
    got = read(folder(pid) / "assessment.json", None)
    if not got:
        return None
    try:
        now = figures(pid)
    except HTTPException:
        now = None
    return {"text": got["text"], "model": got.get("model"), "where": got.get("where", "claude"),
            "stale": now != got.get("figures")}


def marks_key(marks: list) -> str:
    return json.dumps(marks, sort_keys=True)


def geometry(pid: str) -> dict:
    """Camera pan and horizon per frame, for turning picture points into ground points."""
    import numpy as np

    d = folder(pid)
    meta = read(d / "project.json", {})
    people = people_of(pid)
    if not (d / "camera.csv").exists():
        sideline.camera_motion(meta["source"], people.frames).to_csv(
            d / "camera.csv", index=False, float_format="%.2f")
    cam = pd.read_csv(d / "camera.csv")
    zoom = float(meta.get("zoom") or 1.0)
    focal = sideline.FOCAL_PX_AT_1920 * zoom * meta["width"] / 1920
    yaw = -(cam["dx"].cumsum() / focal).to_numpy()
    stamp = (d / "people.csv").stat().st_mtime
    if pid not in _geometry or _geometry[pid][0] != stamp:
        _geometry[pid] = (stamp, sideline.horizon(people.df, meta["height"], len(yaw)))
    ratio, hor = _geometry[pid][1]
    geo = {"focal": focal, "yaw": yaw, "hor": np.asarray(hor), "ratio": ratio,
           "height_m": meta.get("height_m", 1.45), "width": meta["width"], "zoom": zoom,
           "camera": None}
    if (d / "camera.npz").exists():
        marks = read(d / "pitch.json", [])
        radius = float(meta.get("circle_radius_m") or 9.15)
        key = ((d / "camera.npz").stat().st_mtime, marks_key(marks), geo["height_m"], radius)
        if pid not in _cameras or _cameras[pid][0] != key:
            _cameras[pid] = (key, camera.refine(camera.Camera.load(d / "camera.npz"), marks,
                                                geo["height_m"], radius))
        geo["camera"] = _cameras[pid][1]
    return geo


def spot(geo: dict, x: float, y: float, frame: int):
    """A point of the picture that lies on the ground -> metres, or None."""
    if geo["camera"] is not None:
        got = geo["camera"].ground(x, y, frame, geo["height_m"])[0]
        return None if got[0] != got[0] else got
    return sideline.ground_point(x, y, frame, geo["yaw"], geo["hor"], geo["ratio"],
                                 geo["height_m"], geo["width"], geo["zoom"])


def marked_pitch(pid: str, geo: dict):
    pts = read(folder(pid) / "pitch.json", [])
    world = {"corner": [], "goal": [], "circle": [], **{k: [] for k in sideline.LINES}}
    for p in pts:
        w = spot(geo, p["x"], p["y"], p["frame"])
        if w is not None and p["kind"] in world:
            world[p["kind"]].append(w)
    meta = read(folder(pid) / "project.json", {})
    players = int(meta.get("format", 7))
    pitch = sideline.fit_pitch(world["corner"], world["goal"], players, world,
                               meta.get("pitch_width_m") or None)
    if pitch and pitch.get("width_from") == "format" and geo["camera"] is not None:
        # no far line and no width typed: as wide as the opponents (pink bibs) spread
        import numpy as np
        xy, side = scene_of(pid, geo)
        rel = xy[side == 1] - pitch["near_edge"]
        along = rel @ pitch["axis"]
        reach = (rel @ pitch["inward"])[np.abs(along) <= pitch["length"] / 2 + 3]
        if len(reach) > 200:
            wide = float(np.percentile(reach, 98)) + 1.0
            if 8 <= wide <= 80:
                pitch = sideline.fit_pitch(world["corner"], world["goal"], players, world, wide)
                pitch["width_from"] = "players"
    return pitch, world


def scene_of(pid: str, geo: dict):
    """Everyone's ground position and side in every frame they were seen."""
    meta = read(folder(pid) / "project.json", {})
    people = people_of(pid)
    key = (id(people), meta.get("height_m", 1.45), id(geo["camera"]))
    if pid not in _scenes or _scenes[pid][0] != key:
        _scenes[pid] = (key, sideline.scene_cam(people.df, geo["camera"], geo["height_m"])
                        if geo["camera"] is not None else
                        sideline.scene(people.df, geo["yaw"], meta["width"], meta["height"],
                                       geo["height_m"], geo["zoom"]))
    return _scenes[pid][1]


# ------------------------------------------------------------------ jobs

def start(pid: str, label: str, work) -> None:
    if _jobs.get(pid, {}).get("state") == "running":
        raise HTTPException(409, "already working on this video")
    _jobs[pid] = {"state": "running", "step": label, "progress": 0.0, "error": None}

    def run():
        with _work:
            try:
                work(lambda step, p=0.0: _jobs[pid].update(step=step, progress=float(p)))
                _jobs[pid].update(state="done", progress=1.0)
            except Exception as e:  # shown in the page
                traceback.print_exc()
                _jobs[pid].update(state="failed", error=str(e))

    threading.Thread(target=run, daemon=True).start()


def prepare(pid: str, say) -> None:
    """Browser copy of the video, frame times, and everyone in every frame."""
    d = OUT / pid
    meta = read(d / "project.json", {})
    src = meta["source"]
    if not (d / "proxy.mp4").exists():
        say("making a copy the browser can play")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-c:v",
                        "h264_videotoolbox", "-b:v", "8M", "-pix_fmt", "yuv420p",
                        "-fps_mode", "passthrough", "-movflags", "+faststart",
                        str(d / "proxy.tmp.mp4")], check=True)
        os.replace(d / "proxy.tmp.mp4", d / "proxy.mp4")
    if "times" not in meta:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "packet=pts_time", "-of", "csv=p=0",
                              str(d / "proxy.mp4")], capture_output=True, text=True, check=True)
        times = sorted(float(v.strip(",")) for v in out.stdout.split() if v.strip(","))
        info = follow.sv.VideoInfo.from_video_path(src)
        meta.update(times=[round(t, 4) for t in times], width=info.width, height=info.height,
                    fps=follow.true_fps(src))
        write(d / "project.json", meta)
    if not (d / "people.csv").exists():
        follow.find_people(src, "mps", "yolo11m.pt", str(d / "people.csv.tmp"),
                           lambda p: say("finding everyone in the video", p))
        os.replace(d / "people.csv.tmp", d / "people.csv")


def analyse(pid: str, say) -> None:
    """Movement, runs and moments on the ball for the marked player, and the
    data for the board drawn in the page."""
    import numpy as np

    d = OUT / pid
    meta = read(d / "project.json", {})
    marks = read(d / "marks.json", [])
    fps, width = meta["fps"], meta["width"]
    height_m = meta.get("height_m", 1.45)
    zoom = float(meta.get("zoom") or 1.0)
    people = people_of(pid)
    path = follow.follow(people, marks, fps)

    say("measuring camera movement")
    if (d / "camera.csv").exists():
        cam = pd.read_csv(d / "camera.csv")
    else:
        cam = sideline.camera_motion(meta["source"], people.frames)
        cam.to_csv(d / "camera.csv", index=False, float_format="%.2f")
    key = f"{len(path)}_{sum(path) % 100000}"
    ball_file = d / f"ball_near_{key}.csv"
    if ball_file.exists():
        ball = pd.read_csv(ball_file)
    else:
        ball = follow.find_ball_near(meta["source"], people, path, "mps",
                                     lambda p: say("looking for the ball around the player", p))
        ball.to_csv(ball_file, index=False, float_format="%.2f")

    if not (d / "camera.npz").exists():      # where the camera points, frame by frame
        try:
            camera.solve(str(d / "proxy.mp4"), cam["dx"].to_numpy(), people.df, say).save(
                d / "camera.npz")
        except RuntimeError as e:
            print(f"{pid}: camera not solved ({e}); using rough estimates")
    solved = geometry(pid)["camera"]
    say("working out movement", 0.95)
    boxes = {f: people.box[r] for f, r in path.items()}
    track = sideline.ground_track_cam(boxes, solved, fps, height_m) if solved is not None \
        else sideline.ground_track(boxes, cam, width, fps, height_m, zoom)
    # everyone near the player, to judge which way the pitch runs and how big it is
    focal = sideline.FOCAL_PX_AT_1920 * zoom * width / 1920
    yaw = -(cam["dx"].cumsum() / focal).to_numpy()
    df = people.df
    ok = (df["y1"] < meta["height"] - 6) & (df["frame"] < len(yaw)) & (df.index % 5 == 0)
    b = people.box[ok.to_numpy()]
    off = np.arctan(((b[:, 0] + b[:, 2]) / 2 - width / 2) / focal)
    reach = focal * height_m / np.maximum(8.0, b[:, 3] - b[:, 1]) / np.cos(off)
    ang = yaw[df.loc[ok, "frame"].to_numpy()] + off
    everyone = np.column_stack([reach * np.sin(ang), reach * np.cos(ang)])
    if solved is not None:
        everyone = sideline.feet_on_ground(b, df.loc[ok, "frame"].to_numpy(int), solved, height_m)
        everyone = everyone[~np.isnan(everyone).any(axis=1)]
    centre = track[["x", "y"]].median().to_numpy()
    near = everyone[np.hypot(*(everyone - centre).T) < 28]
    mine = track[["x", "y"]].to_numpy()
    basis = np.linalg.svd(near - near.mean(axis=0), full_matrices=False)[2] \
        if len(near) > 50 else np.eye(2)
    if basis[0][0] < 0:  # keep the camera's left on the board's left
        basis[0] = -basis[0]
    if basis[1][1] < 0:  # and the far side of the pitch at the top
        basis[1] = -basis[1]

    pitch, marked = marked_pitch(pid, geometry(pid))
    if pitch:  # the user marked the real pitch: draw everything on it
        centre = pitch["centre"]
        # drawn as the camera sees it: its left on the left, the far side at the top
        along = pitch["axis"] if pitch["axis"][0] >= 0 else -pitch["axis"]
        across = np.array([-along[1], along[0]])
        if across[1] < 0:
            across = -across
        basis = np.array([along, across])
    attack = 1 if not pitch or float(pitch["axis"] @ basis[0]) >= 0 else -1

    def turn(xy):
        return (np.asarray(xy, float) - centre) @ basis.T

    if pitch:
        hi = np.array([pitch["length"] / 2, pitch["width"] / 2])
        lo = -hi
    else:
        both = np.vstack([turn(near), turn(mine)]) if len(near) else turn(mine)
        lo = np.minimum(np.percentile(both, 4, axis=0),
                        np.percentile(turn(mine), 0.5, axis=0)) - 2
        hi = np.maximum(np.percentile(both, 96, axis=0),
                        np.percentile(turn(mine), 99.5, axis=0)) + 2

    runs = sideline.runs(track, fps, basis[0])
    moments_found = sideline.ball_moments(ball, fps)
    old = read(d / "moments.json", [])
    moments = [m for m in old if m["source"] == "manual"]
    for s, e in moments_found:
        frame = int((s + e) // 2)
        was = next((m for m in old if m["source"] == "auto" and abs(m["frame"] - frame) <= fps), {})
        moments.append({"frame": frame, "source": "auto", "outcome": was.get("outcome"),
                        "decision": was.get("decision"), "result": was.get("result")})
    write(d / "moments.json", sorted(moments, key=lambda m: m["frame"]))

    pts = turn(mine)
    frames = track.index.to_numpy()
    board = {
        "pitch": [round(float(v), 2) for v in (*lo, *hi)],
        "pitch_from": pitch["from"] if pitch else "estimate",
        "directed": bool(pitch and pitch["directed"]), "attack": attack,
        "goals": [[round(float(v), 2) for v in turn(g)] for g in marked["goal"]],
        "camera": [round(float(v), 2) for v in turn([0.0, 0.0])],
        "frames": [int(f) for f in frames[::2]],
        "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts[::2]],
        "runs": [],
    }
    for r in runs.itertuples():
        a0, a1 = turn([r.x0, r.y0]), turn([r.x1, r.y1])
        board["runs"].append({"from": [round(float(v), 2) for v in a0],
                              "to": [round(float(v), 2) for v in a1], "kind": r.kind,
                              "frame": int(round(r.start_s * fps)),
                              "length_m": round(r.length_m, 1),
                              "top_kmh": round(r.top_speed * 3.6)})
    players = int(meta.get("format", 7))
    shape = sideline.FORMATS.get(players, sideline.FORMATS[7])
    scale = (hi[0] - lo[0]) / shape[0] if pitch else 1.0
    board["format"] = players
    names = ("box_depth", "box_width", "goal_width", "circle")
    board["markings"] = {n: round(v * scale, 2) for n, v in zip(names, shape[2:])}
    # Shares of time by pitch area are only worth showing when the camera has been
    # calibrated against the painted lines; estimates from the players' sizes are not
    # good enough (the split swings with the assumed zoom).
    board["position_trusted"] = bool(pitch and solved is not None
                                     and pitch["from"] in ("lines", "corners"))
    board["width_from"] = pitch.get("width_from") if pitch else None
    if board["position_trusted"]:
        u = np.clip((pts[:, 0] - lo[0]) / (hi[0] - lo[0]), 0, 0.999)
        w = np.clip((pts[:, 1] - lo[1]) / (hi[1] - lo[1]), 0, 0.999)
        inside = float(((pts >= lo - 3) & (pts <= hi + 3)).all(axis=1).mean())
        thirds = np.bincount((u * 3).astype(int), minlength=3) / len(u)
        lanes = np.bincount((w * 3).astype(int), minlength=3) / len(w)
        board["zones"] = {"thirds": [round(float(v), 3) for v in thirds[::attack]],  # own -> attack
                          "lanes": [round(float(v), 3) for v in lanes[::-attack]],   # left -> right
                          "inside": round(inside, 3)}
    write(d / "board.json", board)

    known = max(1, int(track["speed"].notna().sum()))
    meta["analysed_marks"] = marks_key(marks) + marks_key(read(d / "pitch.json", [])) \
        + str(meta.get("format", 7)) + str(meta.get("zoom") or "") \
        + str(meta.get("pitch_width_m") or "")
    meta["movement"] = {
        "followed_s": round(len(track) / fps),
        "distance_m": round(float(track["step"].sum())),
        "fastest_kmh": round(float(track["speed"].quantile(0.99)) * 3.6),
        "pace": [{"label": n, "share": round(float(((track["speed"] >= a) & (track["speed"] < z))
                                                   .sum()) / known, 3)}
                 for n, a, z in sideline.BANDS],
        "runs": {k: int(v) for k, v in runs["kind"].value_counts().items()} if len(runs) else {},
    }
    write(d / "project.json", meta)


# ------------------------------------------------------------------ pages and API

@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/api/projects")
def projects():
    out = []
    for d in sorted(OUT.glob("*/project.json")):
        meta = read(d, {})
        pid = d.parent.name
        out.append({"id": pid, "title": meta.get("title", pid),
                    "ready": (d.parent / "people.csv").exists() and "times" in meta
                    and (d.parent / "proxy.mp4").exists(),
                    "job": _jobs.get(pid)})
    return out


VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


@app.post("/api/choose")
def choose_file():
    """Open the Mac's own file window and return the chosen video's path."""
    script = ('tell application "System Events" to activate\n'
              'tell application "System Events" to set f to choose file with prompt '
              '"Choose a match video" of type {"public.movie"}\n'
              'return POSIX path of f')
    try:
        got = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                             timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise HTTPException(501, "Could not open the file window; paste the path instead.") from e
    if got.returncode != 0:
        if "-128" in got.stderr:        # the person pressed Cancel
            return {"path": None}
        raise HTTPException(501, "Could not open the file window; paste the path instead.")
    return {"path": got.stdout.strip()}


class NewProject(BaseModel):
    path: str
    title: str | None = None


@app.post("/api/projects")
def add_project(body: NewProject):
    text = body.path.strip().strip("'\"")
    if not text:
        raise HTTPException(400, 'Choose a video first: press "Choose a video…" or paste '
                                 'its path.')
    if text.startswith("file://"):
        text = urllib.parse.unquote(text[7:])
    src = Path(os.path.expanduser(text))
    if not src.is_file():       # a path dragged into a terminal has its spaces escaped
        src = Path(os.path.expanduser(text.replace("\\ ", " ").replace("\\", "")))
    if not src.is_file():
        raise HTTPException(400, f"No file found at {text}")
    if src.suffix.lower() not in VIDEO_TYPES:
        raise HTTPException(400, f"{src.name} does not look like a video "
                                 f"({', '.join(sorted(VIDEO_TYPES))}).")
    for other in OUT.iterdir():
        if read(other / "project.json", {}).get("source") == str(src):
            return {"id": other.name, "already": True}
    pid = base = re.sub(r"[^A-Za-z0-9_-]+", "_", src.stem).strip("_").lower() or "video"
    n = 2
    while (OUT / pid).exists():
        pid, n = f"{base}_{n}", n + 1
    (OUT / pid).mkdir(parents=True)
    write(OUT / pid / "project.json", {"source": str(src), "title": body.title or src.name})
    start(pid, "starting", lambda say: prepare(pid, say))
    return {"id": pid}


def summary(moments: list) -> dict:
    good = sum(m.get("outcome") == "good pass" for m in moments)
    bad = sum(m.get("outcome") == "bad pass" for m in moments)
    touches = [m for m in moments if m.get("outcome") != "not a touch"]
    return {
        "moments": len(touches), "untagged": sum(m.get("outcome") is None for m in moments),
        "good_passes": good, "bad_passes": bad,
        "pass_accuracy": round(100 * good / (good + bad)) if good + bad else None,
        "lost_ball": sum(m.get("outcome") == "lost ball" for m in moments),
        "dribbles": sum(m.get("outcome") == "dribble" for m in moments),
        "shots": sum(m.get("outcome") == "shot" for m in moments),
        "good_decisions": sum(m.get("decision") == "good decision" for m in moments),
        "better_options": sum(m.get("decision") == "better option" for m in moments),
        "goals": sum(m.get("result") == "goal" for m in moments),
        "assists": sum(m.get("result") == "assist" for m in moments),
        "dangerous_attacks": sum(m.get("result") == "dangerous attack" for m in moments),
    }


@app.get("/api/projects/{pid}")
def project(pid: str):
    d = folder(pid)
    meta = read(d / "project.json", {})
    marks = read(d / "marks.json", [])
    moments = read(d / "moments.json", [])
    ready = (d / "people.csv").exists() and "times" in meta and (d / "proxy.mp4").exists()
    if ready and marks:
        for m in moments:
            m["options"] = moment_options(pid, m["frame"], meta["fps"])
    if not ready and _jobs.get(pid, {}).get("state") != "running":
        start(pid, "starting", lambda say: prepare(pid, say))   # pick up where it stopped
    return {
        "id": pid, "title": meta.get("title", pid), "ready": ready,
        "player": meta.get("player", "PLAYER"), "height_m": meta.get("height_m", 1.45),
        "width": meta.get("width"), "height": meta.get("height"), "times": meta.get("times"),
        "marks": [m["frame"] for m in marks], "moments": moments, "summary": summary(moments),
        "movement": meta.get("movement"),
        "board": read(d / "board.json", None),
        "stale": bool(marks) and "analysed_marks" in meta
        and meta["analysed_marks"] != marks_key(marks) + marks_key(read(d / "pitch.json", []))
        + str(meta.get("format", 7)) + str(meta.get("zoom") or "")
        + str(meta.get("pitch_width_m") or ""),
        "format": int(meta.get("format", 7)), "position": meta.get("position", ""),
        "age": meta.get("age", ""), "zoom": float(meta.get("zoom") or 1.0),
        "pitch_width_m": meta.get("pitch_width_m") or None,
        "circle_radius_m": float(meta.get("circle_radius_m") or 9.15),
        "assessment": assessment_of(pid),
        "assessor": coach.backend(),
        "pitch_points": read(d / "pitch.json", []),
        "outcomes": OUTCOMES, "decisions": DECISIONS, "results": RESULTS, "job": _jobs.get(pid),
    }


@app.get("/api/projects/{pid}/status")
def status(pid: str):
    folder(pid)
    return _jobs.get(pid) or {"state": "idle"}


@app.get("/api/projects/{pid}/path")
def player_path(pid: str):
    people, path = people_of(pid), path_of(pid)
    frames = sorted(path)
    return {"frames": frames,
            "boxes": [[int(v) for v in people.box[path[f]]] for f in frames],
            "total": people.frames}


@app.get("/api/projects/{pid}/people")
def people_at(pid: str, frame: int):
    return options_at(pid, frame)


class Mark(BaseModel):
    frame: int
    x: float
    y: float


@app.post("/api/projects/{pid}/marks")
def add_mark(pid: str, body: Mark):
    d = folder(pid)
    row = people_of(pid).at(body.frame, body.x, body.y)
    if row is None:
        return {"ok": False}
    marks = read(d / "marks.json", [])
    write(d / "marks.json", marks + [{"frame": body.frame, "row": int(row)}])
    return {"ok": True}


@app.delete("/api/projects/{pid}/marks")
def remove_marks(pid: str, all: bool = False):
    d = folder(pid)
    marks = read(d / "marks.json", [])
    if all and marks:           # another player: keep the old marks, drop what was written
        write(d / "marks.previous.json", marks)     # about the previous one
        (d / "assessment.json").unlink(missing_ok=True)
    write(d / "marks.json", [] if all else marks[:-1])
    return {"ok": True}


class PitchPoint(BaseModel):
    frame: int
    x: float
    y: float
    kind: str
    replace: int | None = None     # for a goal: 0 his team's goal, 1 the goal they attack


@app.post("/api/projects/{pid}/pitch")
def add_pitch_point(pid: str, body: PitchPoint):
    d = folder(pid)
    if body.kind not in ("corner", "goal", "circle", *sideline.LINES):
        raise HTTPException(400, "unknown kind")
    geo = geometry(pid)
    here = spot(geo, body.x, body.y, body.frame)
    if here is None:
        return {"ok": False}
    pts = read(d / "pitch.json", [])
    new = {k: v for k, v in body.model_dump().items() if k != "replace"}
    goals = [p for p in pts if p["kind"] == "goal"]
    if body.kind == "goal" and body.replace in (0, 1) and len(goals) == 2:
        goals[body.replace] = new
        write(d / "pitch.json", [p for p in pts if p["kind"] != "goal"] + goals)
        return {"ok": True}
    line = body.kind in sideline.LINES
    if body.kind == "circle":
        if sum(p["kind"] == "circle" for p in pts) >= 16:
            return {"ok": False, "full": True}
        write(d / "pitch.json", pts + [new])
        return {"ok": True}
    for q in pts:
        if q["kind"] == body.kind:
            there = spot(geo, q["x"], q["y"], q["frame"])
            if there is not None and float(((here - there) ** 2).sum()) ** 0.5 < (4 if line else 8):
                return {"ok": False, "close": True}
    if sum(p["kind"] == body.kind for p in pts) >= (4 if body.kind == "corner" else 2):
        return {"ok": False, "full": True}
    write(d / "pitch.json", pts + [new])
    return {"ok": True}


@app.delete("/api/projects/{pid}/pitch")
def remove_pitch_points(pid: str, all: bool = False):
    d = folder(pid)
    pts = read(d / "pitch.json", [])
    write(d / "pitch.json", [] if all else pts[:-1])
    return {"ok": True}


@app.post("/api/projects/{pid}/pitch/swap")
def swap_ends(pid: str):
    """The team attacks the other way: exchange the two goal marks."""
    d = folder(pid)
    pts = read(d / "pitch.json", [])
    goals = [p for p in pts if p["kind"] == "goal"]
    write(d / "pitch.json", [p for p in pts if p["kind"] != "goal"] + goals[::-1])
    return {"ok": len(goals) == 2}


@app.get("/api/projects/{pid}/pitch")
def pitch_overlay(pid: str):
    """What the page needs to draw the marked pitch back over the video."""
    import numpy as np

    geo = geometry(pid)
    pitch, world = marked_pitch(pid, geo)
    lines = []
    if pitch:
        a, c = pitch["axis"], pitch["centre"]
        b = np.array([-a[1], a[0]])
        hl, hw = pitch["length"] / 2, pitch["width"] / 2

        def at(u, v):
            return [round(float(t), 2) for t in c + a * u + b * v]

        box = [at(-hl, -hw), at(hl, -hw), at(hl, hw), at(-hl, hw)]
        lines = [[box[i], box[(i + 1) % 4]] for i in range(4)]
    cam = geo["camera"]
    solved = None if cam is None else {
        "zoom": round(cam.focal / (sideline.FOCAL_PX_AT_1920 * cam.width / 1920), 1),
        "height_m": round(cam.ratio * geo["height_m"], 1),
        "to_picture": [[float(f"{v:.5g}") for v in m.ravel()]
                       for m in cam.to_picture(geo["height_m"])]}
    return {"solved": solved,
            "focal": geo["focal"], "camera_m": round(geo["ratio"] * geo["height_m"], 2),
            "yaw": [round(float(v), 4) for v in geo["yaw"]],
            "hor": [round(float(v), 1) for v in geo["hor"]],
            "points": [[round(float(t), 2) for t in w] for k in world for w in world[k]],
            "lines": lines, "size": [round(pitch["length"], 1), round(pitch["width"], 1)]
            if pitch else None, "from": pitch["from"] if pitch else None,
            "width_from": pitch.get("width_from") if pitch else None}


class Settings(BaseModel):
    player: str | None = None
    height_m: float | None = None
    title: str | None = None
    format: int | None = None
    position: str | None = None
    age: str | None = None
    zoom: float | None = None
    pitch_width_m: float | None = None
    circle_radius_m: float | None = None


@app.get("/api/projects/{pid}/assessment/figures")
def assessment_figures(pid: str):
    """Exactly what would be sent to Claude."""
    return figures(pid)


@app.post("/api/projects/{pid}/assessment")
def write_assessment(pid: str):
    sent = figures(pid)
    try:
        got = coach.assess(sent)
    except RuntimeError as e:
        raise HTTPException(502, str(e)) from e
    got["figures"] = sent
    write(folder(pid) / "assessment.json", got)
    return {"ok": True}


@app.post("/api/projects/{pid}/settings")
def settings(pid: str, body: Settings):
    d = folder(pid)
    meta = read(d / "project.json", {})
    for key, value in body.model_dump(exclude_none=True).items():
        meta[key] = value
    write(d / "project.json", meta)
    _scenes.pop(pid, None)      # positions depend on the zoom and the player's height
    _cameras.pop(pid, None)
    return {"ok": True}


@app.post("/api/projects/{pid}/analyse")
def run_analysis(pid: str):
    d = folder(pid)
    if not read(d / "marks.json", []):
        raise HTTPException(400, "mark a player first")
    start(pid, "starting", lambda say: analyse(pid, say))
    return {"ok": True}


class Moment(BaseModel):
    frame: int | None = None
    outcome: str | None = None
    decision: str | None = None
    result: str | None = None


@app.post("/api/projects/{pid}/moments")
def add_moment(pid: str, body: Moment):
    d = folder(pid)
    moments = read(d / "moments.json", [])
    moments.append({"frame": int(body.frame or 0), "source": "manual", "outcome": None,
                    "decision": None})
    write(d / "moments.json", sorted(moments, key=lambda m: m["frame"]))
    return {"ok": True}


@app.post("/api/projects/{pid}/moments/{index}")
def tag_moment(pid: str, index: int, body: Moment):
    d = folder(pid)
    moments = read(d / "moments.json", [])
    if not 0 <= index < len(moments):
        raise HTTPException(404, "no such moment")
    sent = body.model_dump(exclude_unset=True)
    if "outcome" in sent and sent["outcome"] not in (*OUTCOMES, None):
        raise HTTPException(400, "unknown outcome")
    if "decision" in sent and sent["decision"] not in (*DECISIONS, None):
        raise HTTPException(400, "unknown decision")
    if "result" in sent and sent["result"] not in (*RESULTS, None):
        raise HTTPException(400, "unknown result")
    for key in ("outcome", "decision", "result"):
        if key in sent:
            moments[index][key] = sent[key]
    write(d / "moments.json", moments)
    return {"ok": True}


@app.delete("/api/projects/{pid}/moments/{index}")
def remove_moment(pid: str, index: int):
    d = folder(pid)
    moments = read(d / "moments.json", [])
    if 0 <= index < len(moments):
        del moments[index]
    write(d / "moments.json", moments)
    return {"ok": True}


@app.get("/api/projects/{pid}/file/{name}")
def file(pid: str, name: str):
    d = folder(pid)
    if name not in FILES or not (d / name).exists():
        raise HTTPException(404, "not there yet")
    return FileResponse(d / name, media_type=FILES[name])


def main(argv=None):
    import argparse
    import webbrowser

    import uvicorn

    ap = argparse.ArgumentParser(prog="player-analysis ui")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")



if __name__ == "__main__":
    main()
