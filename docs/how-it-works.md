# How it works

```
video ──track──> tracking.csv ──events──> possession, events ──options──> decisions ──render──> events.mp4
```

## 1. Tracking (`tracking.py`)

Every frame: detect people and the ball, follow each person across frames,
assign teams, and map image positions to pitch positions.

| | `--detector broadcast` (default) | `--detector generic` |
|---|---|---|
| Intended for | TV view of a full-size match | youth, small-sided, closer cameras |
| People | roboflow/sports player model | general person detector, kept to people standing on the pitch |
| Teams | image-embedding clusters | shirt colour; referee and keepers set aside as "other" |
| Ball | roboflow/sports ball model on image tiles | the same, plus the general detector's ball class |

In generic mode a track is cut whenever it stops being one person: at a camera
cut, when it jumps across the picture, or when the shirt colour changes and
stays changed (the tracker swapped two players who crossed). Pieces are then
only joined across breaks of up to 1.5 seconds.

Pitch mapping uses the roboflow/sports pitch keypoint model in both modes.
`--pitch LENGTHxWIDTH` gives the real pitch size in metres (default 120x70).

`tracking.csv` has one row per object per frame:

| Column | Meaning |
|---|---|
| `frame`, `time_s` | frame number and time |
| `kind` | `player`, `goalkeeper`, `referee` or `ball` |
| `track_id` | identity of the person (`-1` for the ball) |
| `team` | `0` or `1` (`-1` for referee and ball) |
| `x_m`, `y_m` | position on the pitch in metres |
| `px_x`, `px_y` | position in the image |
| `confidence`, `interpolated` | detector confidence; whether the row was filled in |

## 2. Events (`events.py`)

1. **Clean.** Join tracks broken by occlusion, fill short holes, smooth player
   positions, drop impossible ball positions and bridge short ball gaps.
2. **Possession.** A player has the ball when it is within 1.5 m, and either the
   ball's velocity changes (a touch) or it stays there for a second. Brief
   spells caused by the ball passing close to someone are dropped. A sharp
   change in the ball's direction next to a player counts as a touch.
3. **Events.** Consecutive spells by different players give a `pass` (same
   team), a `turnover` (other team) or a `restart` (long gap or ball out of
   view).

All thresholds are constants at the top of the module.

## 3. Options (`options.py`)

For each pass or turnover, at the moment before the ball is released, every
option is given:

- **safe**: the chance it comes off. A defender who can reach any point of the
  ball's path before the ball lowers it; so does a marked receiver and a long
  pass.
- **threat**: how dangerous the target position is (distance and angle to goal).
- **score**: `safe x threat - (1 - safe) x risk`, where risk is the threat the
  opponent would gain from winning the ball there.

Options considered: pass to feet (shown as PASS, LONG BALL or SWITCH), THROUGH
BALL into space ahead of a team-mate, CARRY FORWARD, and SHOOT. Offside
receivers are excluded and an option too unsafe to complete is never
recommended.

The verdict compares what the player did with the ranking: *best choice*,
*good choice*, *better option available*, or *lost the ball*.

## 4. Render (`render.py`)

Draws the live view (player tags, ball trail, mini-map, scoreboard with
possession), and before each pass pauses the video to show the options, play
each one out as a short simulation, and name the recommendation. After the
pass it shows the verdict.
