"""Where the camera points in every frame, for video filmed from one spot.

A hand-held camera that stays in one place only turns. The background (trees,
fences, buildings, pitch lines) then moves between two frames exactly as a
rotation says it should, which gives three things without anyone clicking:

* the zoom (focal length), because only the right one makes the motion a rotation;
* the direction the camera points in every frame, free of drift, because every
  frame is matched against a small set of reference frames, not against its
  neighbour;
* which way is up and how high the camera is, from the people standing in view.

With those, a point of the picture that lies on the ground has one place on the
ground, and a place on the ground has one point in every picture.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

KEY_STEP_PX = 170       # a new reference frame every this much panning
KEY_REACH_PX = 620      # reference frames this close in pan are matched to each other
MIN_INLIERS = 30
SIZE = (960, 540)       # features are found at this size


class Camera:
    def __init__(self, focal: float, turn: np.ndarray, up: np.ndarray, ratio: float,
                 size: tuple, solved: np.ndarray):
        self.focal = float(focal)           # pixels, at the video's own size
        self.turn = np.asarray(turn, float)  # per frame: camera axes in the world (3x3)
        self.up = np.asarray(up, float)
        self.ratio = float(ratio)           # camera height / height of a typical person box
        self.width, self.height = int(size[0]), int(size[1])
        self.solved = np.asarray(solved, bool)
        ahead = self.turn[0][:, 2]
        e2 = ahead - (ahead @ self.up) * self.up
        self.e2 = e2 / np.linalg.norm(e2)   # along the ground, the way frame 0 faces
        self.e1 = np.cross(self.e2, self.up)  # along the ground, to its right

    def save(self, path) -> None:
        np.savez_compressed(path, focal=self.focal, turn=self.turn.astype(np.float32),
                            up=self.up, ratio=self.ratio, size=(self.width, self.height),
                            solved=self.solved)

    @staticmethod
    def load(path) -> "Camera":
        z = np.load(path)
        return Camera(float(z["focal"]), z["turn"], z["up"], float(z["ratio"]),
                      tuple(z["size"]), z["solved"])

    def rays(self, x, y, frame) -> np.ndarray:
        """Direction in the world of each picture point (frame may be an array)."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        f = np.clip(np.broadcast_to(np.asarray(frame, int), x.shape), 0, len(self.turn) - 1)
        local = np.column_stack([(x - self.width / 2) / self.focal,
                                 (y - self.height / 2) / self.focal, np.ones(len(x))])
        return np.einsum("nij,nj->ni", self.turn[f], local)

    def ground(self, x, y, frame, height_m: float, lift: float = 0.0) -> np.ndarray:
        """Picture points -> metres on the ground (x to the right and y ahead, as the
        camera faced in frame 0). `lift`: the point is this far above the ground.
        Rows are NaN where the point is at or above the horizon."""
        r = self.rays(x, y, frame)
        down = -(r @ self.up)
        reach = np.where(down > 0.02, (self.ratio * height_m - lift) / np.maximum(down, 1e-9),
                         np.nan)
        return np.column_stack([reach * (r @ self.e1), reach * (r @ self.e2)])

    def to_picture(self, height_m: float) -> np.ndarray:
        """Per frame, the 3x3 matrix taking ground (x, y, 1) to picture (u, v, w)."""
        k = np.array([[self.focal, 0, self.width / 2], [0, self.focal, self.height / 2],
                      [0, 0, 1.0]])
        plane = np.column_stack([self.e1, self.e2, -self.ratio * height_m * self.up])
        return np.einsum("ij,njk,kl->nil", k, self.turn.transpose(0, 2, 1), plane)


def _rotation(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = u @ np.diag([1, 1, -1]) @ vt
    return r


def _k(focal: float, size: tuple) -> np.ndarray:
    return np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])


def _between(h: np.ndarray, focal: float, size: tuple) -> tuple[np.ndarray, float]:
    """The rotation a picture-to-picture matrix stands for, and how far it is from one."""
    k = _k(focal, size)
    m = np.linalg.inv(k) @ h @ k
    det = np.linalg.det(m)
    if det <= 0:
        return np.eye(3), 9.0
    m = m / np.cbrt(det)
    r = _rotation(m)
    return r, float(np.linalg.norm(m - r))


class _Matcher:
    def __init__(self, boxes: dict, size: tuple):
        self.sift = cv2.SIFT_create(nfeatures=1800)
        self.bf = cv2.BFMatcher()
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.boxes, self.scale = boxes, size[0] / SIZE[0]

    def features(self, frame: int, img: np.ndarray):
        g = self.clahe.apply(cv2.cvtColor(cv2.resize(img, SIZE), cv2.COLOR_BGR2GRAY))
        mask = np.full(g.shape, 255, np.uint8)
        for x0, y0, x1, y1 in self.boxes.get(frame, ()):       # people move: leave them out
            x0, y0, x1, y1 = (int(v / self.scale) for v in (x0, y0, x1, y1))
            mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = 0
        pts, des = self.sift.detectAndCompute(g, mask)
        return np.array([p.pt for p in pts], np.float32).reshape(-1, 2) * self.scale, des

    def between(self, a, b):
        """Matrix taking picture points of a to those of b, and how many points agree."""
        if a[1] is None or b[1] is None or len(a[0]) < 12 or len(b[0]) < 12:
            return None, 0
        good = [m for m, n in (p for p in self.bf.knnMatch(a[1], b[1], k=2) if len(p) == 2)
                if m.distance < 0.75 * n.distance]
        if len(good) < 12:
            return None, 0
        h, inl = cv2.findHomography(a[0][[m.queryIdx for m in good]],
                                    b[0][[m.trainIdx for m in good]], cv2.USAC_MAGSAC, 3.0)
        return (h, int(inl.sum())) if h is not None else (None, 0)


def reference_frames(shift: np.ndarray) -> list[int]:
    """Frames spread over the whole sweep of the camera, and over the clip's length,
    each picked where the camera was moving least."""
    pan = np.cumsum(shift)
    still = pd.Series(np.abs(shift)).rolling(7, center=True, min_periods=1).mean().to_numpy()
    part = np.minimum(2, np.arange(len(pan)) * 3 // max(1, len(pan)))
    best: dict = {}
    for f in range(0, len(pan), 5):
        key = (int(np.floor(pan[f] / KEY_STEP_PX)), int(part[f]))
        if key not in best or still[f] < still[best[key]]:
            best[key] = f
    return sorted(set(best.values()) | {0})


def focal_from(pairs: dict, size: tuple) -> float:
    """The focal length that best makes the matched motions pure rotations."""
    hs = [h for h, n in pairs.values() if n >= 60]
    if len(hs) < 3:
        raise RuntimeError("the camera did not turn enough to measure its zoom")

    def cost(f):
        return float(np.median([_between(h, f, size)[1] for h in hs]))
    grid = np.geomspace(0.35 * size[0], 4.5 * size[0], 90)
    f0 = grid[int(np.argmin([cost(f) for f in grid]))]
    fine = np.linspace(f0 * 0.93, f0 * 1.07, 57)
    return float(fine[int(np.argmin([cost(f) for f in fine]))])


def _place(keys: list, pairs: dict, focal: float, size: tuple) -> dict:
    """World direction of every reference frame, from the pairwise rotations."""
    rel = {k: _between(h, focal, size)[0] for k, (h, n) in pairs.items()}   # a's axes -> b's
    weight = {k: n for k, (h, n) in pairs.items()}
    world = {keys[0]: np.eye(3)}
    while len(world) < len(keys):       # grow along the best-matched links
        link = max((k for k in rel if (k[0] in world) != (k[1] in world)),
                   key=lambda k: weight[k], default=None)
        if link is None:
            break
        a, b = link
        if b in world:
            world[a] = world[b] @ rel[link]
        else:
            world[b] = world[a] @ rel[link].T
    for _ in range(30):                 # then let every link have its say
        for node in keys[1:]:
            if node not in world:
                continue
            total = np.zeros((3, 3))
            for (a, b), r in rel.items():
                if a == node and b in world:
                    total += weight[(a, b)] * world[b] @ r
                elif b == node and a in world:
                    total += weight[(a, b)] * world[a] @ r.T
            if total.any():
                world[node] = _rotation(total)
    return world


def upright(cam_turn: np.ndarray, focal: float, size: tuple, people: pd.DataFrame,
            frame_height: int) -> tuple[np.ndarray, float]:
    """Which way is up, and the camera's height in units of a typical person box:
    the one ground plane and person height for which every standing person's box
    top lands where it is seen, given where their feet are."""
    p = people[(people["conf"] >= 0.5) & (people["y1"] < frame_height - 8) & (people["y0"] > 4)
               & (people["frame"] < len(cam_turn))]
    tall, wide = p["y1"] - p["y0"], p["x1"] - p["x0"]
    p = p[(tall > 40) & (tall > 1.8 * wide)]
    if len(p) > 40000:
        p = p.iloc[:: len(p) // 40000 + 1]
    if len(p) < 50:
        raise RuntimeError("too few people in view to find the ground")
    f = p["frame"].to_numpy(int)
    mid = ((p["x0"] + p["x1"]) / 2).to_numpy()

    def rays(y):
        local = np.column_stack([(mid - size[0] / 2) / focal, (y - size[1] / 2) / focal,
                                 np.ones(len(mid))])
        r = np.einsum("nij,nj->ni", cam_turn[f], local)
        return r / np.linalg.norm(r, axis=1, keepdims=True)
    top = p["y0"].to_numpy()
    feet = rays(p["y1"].to_numpy())
    start = -np.mean(cam_turn[f][:, :, 1], axis=0)      # roughly up: against the picture's "down"
    start /= np.linalg.norm(start)
    t1 = np.cross(start, [0.0, 0.0, 1.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(start, t1)

    def miss(v):                        # where each box's top should be, against where it is
        up = start + v[0] * t1 + v[1] * t2
        up /= np.linalg.norm(up)
        down = np.maximum(-(feet @ up), 1e-3)
        crown = feet / down[:, None] + v[2] * up        # top of the head, camera 1 unit up
        local = np.einsum("nji,nj->ni", cam_turn[f], crown)
        return (size[1] / 2 + focal * local[:, 1] / np.maximum(local[:, 2], 1e-6) - top) / tall_px
    tall_px = (p["y1"] - p["y0"]).to_numpy()
    best = None
    for guess in (0.25, 0.5, 0.9):
        got = least_squares(miss, [0.0, 0.0, guess], loss="soft_l1", f_scale=0.08)
        if best is None or got.cost < best.cost:
            best = got
    up = start + best.x[0] * t1 + best.x[1] * t2
    up /= np.linalg.norm(up)
    if not 0.02 < best.x[2] < 2.0:
        raise RuntimeError("could not find the ground from the people in view")
    return up, float(1.0 / best.x[2])


def refine(cam: Camera, marks: list, height_m: float, radius_m: float = 9.15) -> Camera:
    """Correct the ground plane from what is painted on it. `marks` are picture
    points {frame, x, y, kind}: two on each pitch line (the goal lines must come
    out parallel, the touchlines square to them) and five or more round the centre
    circle (it must come out round, and the right size, which also sets the scale).
    People alone leave about a degree of tilt and a sixth of the height in doubt."""
    by: dict = {}
    for m in marks:
        by.setdefault(m["kind"], []).append((m["x"], m["y"], m["frame"]))
    lines = {k: np.array(v[:2]) for k, v in by.items() if k.endswith("_line") and len(v) >= 2}
    ring = np.array(by.get("circle", []))
    goal = [k for k in ("own_line", "attack_line") if k in lines]
    side = [k for k in ("near_line", "far_line") if k in lines]
    if len(ring) < 5 and len(goal) + len(side) < 2:
        return cam
    t1 = np.cross(cam.up, [0.0, 0.0, 1.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(cam.up, t1)

    def moved(v):
        up = cam.up + v[0] * t1 + v[1] * t2
        return Camera(cam.focal, cam.turn, up / np.linalg.norm(up), cam.ratio * np.exp(v[2]),
                      (cam.width, cam.height), cam.solved)

    def miss(v):
        c = moved(v)
        way = {}
        for k, p in lines.items():
            g = c.ground(p[:, 0], p[:, 1], p[:, 2].astype(int), height_m)
            d = g[1] - g[0]
            way[k] = d / max(1e-9, float(np.linalg.norm(d)))
        out = [v[0] / 0.035, v[1] / 0.035, v[2] / (0.25 if len(ring) >= 5 else 0.01)]
        if any(np.isnan(w).any() for w in way.values()):
            return np.array(out + [9.0] * (3 + len(ring)))
        if len(goal) == 2:
            a, b = way[goal[0]], way[goal[1]]
            out.append((a[0] * b[1] - a[1] * b[0]) / 0.05)
        out += [float(way[g] @ way[t]) / 0.05 for g in goal for t in side]
        if len(ring) >= 5:
            g = c.ground(ring[:, 0], ring[:, 1], ring[:, 2].astype(int), height_m)
            if np.isnan(g).any():
                return np.array(out + [9.0] * (1 + len(ring)))
            (a, b, k), *_ = np.linalg.lstsq(np.column_stack([2 * g, np.ones(len(g))]),
                                            (g ** 2).sum(axis=1), rcond=None)
            r = float(np.sqrt(max(1e-6, k + a * a + b * b)))
            out.append((r - radius_m) / 0.1)
            out += list((np.hypot(g[:, 0] - a, g[:, 1] - b) - r) / 0.3)
        return np.array(out)
    size = len(miss(np.zeros(3)))

    def padded(v):
        m = miss(v)
        return np.pad(m, (0, max(0, size - len(m))))[:size]
    got = least_squares(padded, np.zeros(3), loss="soft_l1", f_scale=2.0)
    return moved(got.x)


def steady(turn: np.ndarray, solved: np.ndarray, step: np.ndarray, focal: float, size: tuple,
           spread: float = 12.0) -> np.ndarray:
    """Matching against reference frames has no drift but wobbles by a pixel or two
    from frame to frame; the picture's own frame-to-frame motion is smooth but
    drifts. Keep the fine motion from the second and the long-run direction from
    the first, so that lines drawn on the pitch stay put."""
    total = len(turn)
    k = _k(focal, size)
    run = np.empty_like(turn)
    run[0] = np.eye(3)
    for f in range(1, total):
        move = np.array([[1, 0, step[f, 0]], [0, 1, step[f, 1]], [0, 0, 1.0]])
        run[f] = run[f - 1] @ _rotation(np.linalg.inv(k) @ move @ k).T
    fix = np.einsum("nij,nkj->nik", turn, run)            # what the smooth path gets wrong
    reach = int(3 * spread)
    bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) / spread) ** 2)
    have = solved.astype(float)
    weight = np.maximum(np.convolve(have, bell, mode="same"), 1e-9)
    calm = np.stack([np.convolve(fix[:, i, j] * have, bell, mode="same") / weight
                     for i in range(3) for j in range(3)], axis=1).reshape(total, 3, 3)
    u, _, vt = np.linalg.svd(calm)
    return np.einsum("nij,njk,nkl->nil", u, vt, run)


def solve(video: str, shift: np.ndarray, people: pd.DataFrame, say=None, every: int = 3) -> Camera:
    """Follow the camera through the whole video. `shift` is the rough sideways
    shift of the picture per frame (sideline.camera_motion), used only to choose
    which reference frame to compare each frame with."""
    cap = cv2.VideoCapture(video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total = len(shift)
    pan = np.cumsum(shift)
    boxes = {f: g[["x0", "y0", "x1", "y1"]].to_numpy() for f, g in people.groupby("frame")}
    match = _Matcher(boxes, size)
    keys = reference_frames(shift)
    wanted = set(keys) | set(range(0, total, every))
    feats, frames = {}, {}
    small, window = (480, 270), cv2.createHanningWindow((480, 270), cv2.CV_32F)
    step, before = np.zeros((total, 2)), None
    for f in range(total):              # one pass: features of every frame we will use
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(img, small), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if before is not None:          # how the whole picture moved since the last frame
            step[f] = np.array(cv2.phaseCorrelate(before, g, window)[0]) * size[0] / small[0]
        before = g
        if f in wanted:
            got = match.features(f, img)
            (feats if f in keys else frames)[f] = got
            if f in keys and f % every == 0:
                frames[f] = got
        if say and f % 150 == 0:
            say("following the camera", 0.6 * f / total)
    cap.release()
    keys = [k for k in keys if k in feats]

    pairs = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if abs(pan[a] - pan[b]) <= KEY_REACH_PX:
                h, n = match.between(feats[a], feats[b])
                if n >= MIN_INLIERS:
                    pairs[(a, b)] = (h, n)
    focal = focal_from(pairs, size)
    world = _place(keys, pairs, focal, size)
    if say:
        say("following the camera", 0.7)

    turn = np.full((total, 3, 3), np.nan)
    placed = sorted(world)
    for n, (f, got) in enumerate(sorted(frames.items())):
        if f in world:
            turn[f] = world[f]
            continue
        for k in sorted(placed, key=lambda k: abs(pan[k] - pan[f]) + 0.02 * abs(k - f))[:3]:
            h, inl = match.between(got, feats[k])
            if inl >= MIN_INLIERS:
                r, off = _between(h, focal, size)
                if off < 0.25:
                    turn[f] = world[k] @ r
                    break
        if say and n % 100 == 0:
            say("following the camera", 0.7 + 0.3 * n / max(1, len(frames)))
    solved = ~np.isnan(turn[:, 0, 0])
    if solved.sum() < 2:
        raise RuntimeError("could not follow the camera in this video")
    known = np.flatnonzero(solved)
    for f in np.flatnonzero(~solved):   # frames in between: blend the neighbours
        j = np.searchsorted(known, f)
        a, b = known[max(0, j - 1)], known[min(len(known) - 1, j)]
        t = 0.0 if a == b else (f - a) / (b - a)
        turn[f] = _rotation((1 - t) * turn[a] + t * turn[b])
    turn = steady(turn, solved, step, focal, size)
    turn = np.einsum("ij,njk->nik", turn[0].T, turn)        # the world is frame 0's view
    up, ratio = upright(turn, focal, size, people, size[1])
    return Camera(focal, turn, up, ratio, size, solved)


def cached(folder: Path):
    path = Path(folder) / "camera.npz"
    return Camera.load(path) if path.exists() else None
