# player-analysis

[![CI](https://github.com/MohammedDiab1/player-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/MohammedDiab1/player-analysis/actions/workflows/ci.yml)

> **Permission required.** This code may be read, but not used, copied or
> modified without the owner's written permission. See [Licence](#licence).

Turn football match video into coaching feedback: who had the ball, what they
did with it, what else was on, and which option was best.

The output is a video that pauses before each pass, plays out the options the
player had (ball against the nearest defender), recommends one, and then gives
a verdict on what the player actually did.

## Quick start

Requires macOS on Apple Silicon, Python 3.11 and ffmpeg.

```bash
git clone git@github.com:MohammedDiab1/player-analysis.git
cd player-analysis
./scripts/setup.sh          # environment, models, sample clips, validation data
. .venv/bin/activate

player-analysis run --source data/clips/121364_0.mp4 --out-dir out/demo \
    --names "GREEN,RED" --colors "#8CFF5A,#FF4B4B"
open out/demo/events.mp4
```

Tracking takes about 15 seconds per second of video on an M-series Mac.

## The app

```bash
player-analysis ui
```

Opens a page in the browser with every video in one place. Add a video by its
path, click a player in the video to follow them, run the analysis, and get an
analysis board (pitch with heat map, runs by direction, moments on the ball)
next to the video. Tag each moment (good pass, bad pass, lost ball, good
decision, better option) and the pass and decision counts update. Everything
stays on your computer.

## Commands

`run` chains the four steps; each can also be run alone.

| Command | Reads | Writes |
|---|---|---|
| `player-analysis track` | video | `tracking.csv`, `summary.txt`, `meta.json` |
| `player-analysis events` | `tracking.csv` | `tracking_clean.csv`, `possession.csv`, `events.csv`, `players.csv` |
| `player-analysis options` | the files above | `decisions.csv` |
| `player-analysis render` | video and the files above | `events.mp4` |
| `player-analysis player` | video and the files above | `player_<n>/focus.mp4`, `reel.mp4`, `report.png` for one player |
| `player-analysis validate-events` | Metrica sample games | precision and recall for passes and turnovers |
| `player-analysis validate-options` | Metrica sample games | how often the real receiver is a top option |

For youth, small-sided or closer-camera footage use the general detector and
give the real pitch size:

```bash
player-analysis run --source match.mp4 --out-dir out/match --detector generic --pitch 65x45
```

For a long video add `--fast` (lighter detector, about 4x quicker). Tracking is
saved in one-minute chunks under `<out-dir>/chunks`; if a run stops, start the
same command again and it carries on. Frames with no pitch in view (close-ups,
crowd) are skipped.

To follow one player, find their number and then ask for them:

```bash
player-analysis player --source match.mp4 --dir out/match --list 5      # ids.jpg: numbers at 5 s
player-analysis player --source match.mp4 --dir out/match --id 19 --name "ANNA"
player-analysis player --source match.mp4 --dir out/match --pick        # or click the player
```

Numbers are tracker numbers, not shirt numbers: a player who leaves the picture
can come back with a new one. Join them by hand with `--id 19,27`.

For footage with no usable pitch markings (phone video, training sessions),
`follow` marks one player in the picture and keeps the spotlight on them:

```bash
player-analysis follow --source clip.mov --dir out/clip --pick --name "ANNA"
```

Click the player; where the spotlight later leaves them, click them again.

## Repository layout

```
src/player_analysis/
    cli.py          command-line entry point
    tracking.py     video -> positions (detection, tracking, teams, pitch mapping)
    events.py       cleaning, track re-linking, possession, passes, turnovers
    options.py      options for the player on the ball and the recommendation
    render.py       coaching video
    player.py       one player: spotlight video, reel and report
    follow.py       mark and follow one player in any video (no pitch needed)
    sideline.py     estimated movement for hand-held footage (heat map, runs)
    ui/             the local web app
    paths.py        where models and data live
    validation/     scoring against hand-labelled games
tests/              unit tests on synthetic play (no video or models needed)
docs/               how it works, and how well
scripts/setup.sh    one-time setup
```

Models, clips, validation data and results (`models/`, `data/`, `out/`) are
downloaded or generated, and are not in the repository.

## Documentation

- [How it works](docs/how-it-works.md): each stage, its rules and its output files
- [Accuracy and limits](docs/accuracy.md): measured results and what does not work yet

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

The core (`events`, `options`) needs only numpy, pandas and scipy; the video
stages need the `video` extra.

## Credits

Detection models, pitch mapping and the team classifier come from
[roboflow/sports](https://github.com/roboflow/sports). Validation uses the
[Metrica Sports sample data](https://github.com/metrica-sports/sample-data).

## Written assessment (optional)

In the app's player report, "Write the assessment" gives the figures in the report to a language
model and adds a written assessment: what the clip shows, moments worth watching again, and what
to work on. Only numbers are given to it: no video, no pictures, no name.

By default it uses a local model served by [Ollama](https://ollama.com) on the same computer, so
nothing leaves the machine:

```bash
ollama pull gemma4:31b        # once, about 19 GB (smaller: gemma4:12b, gemma3:4b)
player-analysis ui
```

`PLAYER_ANALYSIS_LOCAL_MODEL` picks another local model. To use Claude (Anthropic's API) instead:

```bash
export PLAYER_ANALYSIS_ASSESSOR=claude ANTHROPIC_API_KEY=...
player-analysis ui
```

## Licence

All rights reserved. The code is public to read, but **any use requires the
owner's written permission**. See [LICENSE](LICENSE); to ask, open an
[issue](https://github.com/MohammedDiab1/player-analysis/issues).
