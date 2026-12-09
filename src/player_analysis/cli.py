"""Command line: `player-analysis <command> [options]`."""

import importlib
import sys

COMMANDS = {
    "track": ("tracking", "video -> tracking.csv (players and ball, pitch metres)"),
    "events": ("events", "tracking.csv -> possession, passes, turnovers, player stats"),
    "options": ("options", "rate each decision's options -> decisions.csv"),
    "render": ("render", "coaching video with paused decision reviews"),
    "player": ("player", "follow one player: spotlight video, reel and report"),
    "follow": ("follow", "mark one player in any video and follow them (no pitch needed)"),
    "ui": ("ui.server", "open the app: all videos and their analysis in one place"),
    "validate-events": ("validation.metrica", "score passes/turnovers on Metrica"),
    "validate-options": ("validation.options", "score the options model on Metrica"),
    "tune": ("validation.tune", "sweep event thresholds on Metrica game 1"),
}


def run(argv):
    """track + events + options + render in one go."""
    import argparse
    import os

    ap = argparse.ArgumentParser(prog="player-analysis run")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--detector", default="broadcast", choices=["broadcast", "generic"])
    ap.add_argument("--pitch", default="120x70")
    ap.add_argument("--max-seconds")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--names", default="TEAM A,TEAM B")
    ap.add_argument("--colors", default="#FF5C8A,#35C9FF")
    a = ap.parse_args(argv)
    track = ["--source", a.source, "--out-dir", a.out_dir, "--detector", a.detector,
             "--pitch", a.pitch]
    if a.max_seconds:
        track += ["--max-seconds", a.max_seconds]
    if a.fast:
        track += ["--fast"]
    call("track", track)
    call("events", ["--tracking", os.path.join(a.out_dir, "tracking.csv")])
    call("options", ["--dir", a.out_dir])
    call("render", ["--source", a.source, "--dir", a.out_dir, "--names", a.names,
                    "--colors", a.colors])


def call(command, argv):
    module = importlib.import_module(f"player_analysis.{COMMANDS[command][0]}")
    module.main(argv)


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help") or args[0] not in {*COMMANDS, "run"}:
        print("usage: player-analysis <command> [options]\n")
        print(f"  {'run':<17} track + events + options + render in one go")
        for name, (_, text) in COMMANDS.items():
            print(f"  {name:<17} {text}")
        raise SystemExit(0 if args and args[0] in ("-h", "--help") else 1)
    if args[0] == "run":
        run(args[1:])
    else:
        call(args[0], args[1:])


if __name__ == "__main__":
    main()
