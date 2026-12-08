# player-analysis

Turn football match video into coaching feedback: who had the ball, what they
did with it, what else was on, and which option was best.

The output is a video that pauses before each pass, plays out the options the
player had (ball against the nearest defender), recommends one, and then gives
a verdict on what the player actually did.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Video to positions | `extract_tracking.py` | `tracking.csv` (players, goalkeepers, referees, ball; pitch metres and pixels) |
| Clean and detect events | `analyse.py` | `tracking_clean.csv`, `possession.csv`, `events.csv`, `players.csv` |
| Rate the options | `options.py` | `decisions.csv` |
| Coaching video | `render_events.py` | `events.mp4` |

Detection, tracking, team assignment and pitch mapping come from
[roboflow/sports](https://github.com/roboflow/sports). Everything after that
(cleaning, track re-linking, possession, passes, turnovers, options, rendering)
is in this repo.

## Setup

macOS with Apple Silicon, Python 3.11, ffmpeg.

```bash
./setup.sh
```

This clones roboflow/sports and the Metrica sample data, creates `.venv`, and
downloads the pretrained models and five 30-second sample clips.

## Run

```bash
. .venv/bin/activate
CLIP=sports/examples/soccer/data/121364_0.mp4
python extract_tracking.py --source $CLIP --out-dir out/demo
python analyse.py --tracking out/demo/tracking.csv
python options.py --dir out/demo
python render_events.py --source $CLIP --dir out/demo --names "GREEN,RED" --colors "#8CFF5A,#FF4B4B"
```

Extraction takes about 15 seconds per second of video on an M-series Mac.

## What the options model considers

For the player on the ball, each option gets a **safety** (can a defender reach
the ball's path first, is the receiver marked, how long is the pass) and a
**threat** (how dangerous the target position is):

- pass to feet, including long balls and switches of play
- through ball into space ahead of a team-mate
- carrying the ball forward
- shooting, when in range with a clear path

Options in an offside position are excluded, and an option too unsafe to
complete is never recommended.

## How good is it

Scored against the hand-labelled [Metrica sample games](https://github.com/metrica-sports/sample-data)
(thresholds tuned on game 1, numbers below are game 2, first half):

| | Precision | Recall |
|---|---|---|
| Passes | 92% | 83% |
| Turnovers (both players right) | 49% | 54% |

For the options model, the player who really received the pass is the model's
top-ranked option 40% of the time and in its top three 72% (chance: 9% and 27%).

```bash
python validate_metrica.py --game 2
python validate_metrica.py --game 2 --noise 0.3 --fragment 30
python validate_options.py --game 2
```

## Known limits

- Turnovers are only about half right.
- The ball in the air is mapped to the wrong ground position.
- Only players visible in the frame are known.
- The safety number is conservative and threat is a simple distance-to-goal
  formula; a "better option" verdict is a prompt for discussion, not a ruling.
- The pretrained models expect a broadcast view of a full-size pitch. On a
  7-a-side youth match filmed with a panning touchline camera, pitch mapping,
  player detection, team assignment and ball detection all failed.
