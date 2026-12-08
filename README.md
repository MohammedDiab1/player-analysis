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

## Commands

`run` chains the four steps; each can also be run alone.

| Command | Reads | Writes |
|---|---|---|
| `player-analysis track` | video | `tracking.csv`, `summary.txt`, `meta.json` |
| `player-analysis events` | `tracking.csv` | `tracking_clean.csv`, `possession.csv`, `events.csv`, `players.csv` |
| `player-analysis options` | the files above | `decisions.csv` |
| `player-analysis render` | video and the files above | `events.mp4` |
| `player-analysis validate-events` | Metrica sample games | precision and recall for passes and turnovers |
| `player-analysis validate-options` | Metrica sample games | how often the real receiver is a top option |

For youth, small-sided or closer-camera footage use the general detector and
give the real pitch size:

```bash
player-analysis run --source match.mp4 --out-dir out/match --detector generic --pitch 65x45
```

## Repository layout

```
src/player_analysis/
    cli.py          command-line entry point
    tracking.py     video -> positions (detection, tracking, teams, pitch mapping)
    events.py       cleaning, track re-linking, possession, passes, turnovers
    options.py      options for the player on the ball and the recommendation
    render.py       coaching video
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

## Licence

All rights reserved. The code is public to read, but **any use requires the
owner's written permission**. See [LICENSE](LICENSE); to ask, open an
[issue](https://github.com/MohammedDiab1/player-analysis/issues).
