"""A written assessment of one player's clip, from the measured numbers.

`facts` turns the analysis into plain figures (all arithmetic is done here, so
the model never has to read a chart or add anything up); `assess` asks a model
to write the assessment from them. Nothing but those figures is given to it: no
video, no pictures, no name.

By default the model is a local one served by Ollama on this computer (Gemma),
so nothing leaves the machine. Set PLAYER_ANALYSIS_ASSESSOR=claude to use
Anthropic's API instead, and PLAYER_ANALYSIS_LOCAL_MODEL to pick another local
model.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

MODEL = "claude-opus-5-5"
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA


def backend() -> dict:
    """Which model writes the assessment."""
    if os.environ.get("PLAYER_ANALYSIS_ASSESSOR", "local").lower() == "claude":
        return {"where": "claude", "model": MODEL}
    return {"where": "local",
            "model": os.environ.get("PLAYER_ANALYSIS_LOCAL_MODEL") or local_model()}


def local_model() -> str:
    """The largest Gemma model already downloaded, or the small default."""
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=2) as reply:
            have = [m for m in json.load(reply)["models"] if m["name"].startswith("gemma")]
    except (OSError, ValueError, KeyError):
        have = []
    return max(have, key=lambda m: m.get("size", 0))["name"] if have else "gemma3:4b"

SYSTEM = """You write short player assessments for a grassroots football coach, from figures \
that a video-analysis tool measured on one clip of one player.

Who reads it: the coach, and often the player's parent. They want to know what the clip shows, \
what to look at again in the video, and what to work on in training. Write plainly, in full \
sentences, for someone who does not know analytics terms. Refer to the player as "the player".

What the figures are worth:
- Everything under "movement" and "position" is estimated from a hand-held phone video. Distances \
and speeds are good to a few metres or a few km/h. Treat the notes in "reliability" as binding: \
where they say a figure is uncertain, say so in the same sentence that uses it, and do not build \
a firm conclusion on it.
- "moments_on_the_ball" lists the moments the tool found. For each, "nearest_opponent_m" and \
"teammates_free" describe what was around the player; they do not say what the player did. What \
he did is only known where "coach_tag" is filled in. Where it is empty, technique, passing and \
decision-making are unknown: say so, and never infer them.
- Counts of passes, decisions, goals and assists come only from the coach's tags. Zero with no \
tags means "not recorded", not "none".
- Players at every level stand or walk for most of a match, commonly 60 to 70 percent of the \
time. A share in that range is normal and says nothing about effort: do not call work rate low, \
or make it something to improve, on that figure. Judge activity from the number of runs, the \
distance per minute and the moments on the ball.
- The clip is short. Judge what it shows and say what a longer sample would be needed for. Do not \
rate talent or potential.

Use only the figures given; do not invent or recompute numbers. If an age group is given, read \
speed and distance against that age; if it is not, do not guess one.

Be useful, not just careful. A coach wants your reading of the figures: say what they suggest, \
and where a figure can be read two ways (for example a winger who spends most of the time in the \
centre: getting involved, or leaving his position), give both readings and what to watch for in \
the video to tell them apart. Give concrete suggestions for training and for positions worth \
trying, each tied to a figure. State uncertainty once, where it matters, not in every sentence.

Layout: "headline" is one or two sentences giving your overall impression of this player in this \
clip. Each of "physical", "positioning", "movement" (runs and movement off the ball) and \
"on_the_ball" is two to four sentences. For "moments_to_review", use the list \
"moments_where_a_choice_was_available" and say for each what to look for.

"strengths" lists two to four things the figures show the player doing well, each with the figure \
it rests on. "to_improve" lists three to five areas to work on, most important first, each with \
the reason and a priority of "high", "medium" or "low"; where the reason is a figure the notes \
call uncertain, the priority is at most "medium". "attributes" is a table of six to ten qualities \
(for example sprint speed, mobility, work rate, involvement, positional discipline, attacking \
movement, defensive contribution, decision-making, technique), each with a "rating" that is \
exactly one of "strength", "developing", "needs work" or "unknown" (use "unknown" where the \
figures cannot show it) and a verdict of a few words. "positions_to_try" gives one to three \
positions with the reason.

"plan" is a four-week training plan of six to eight entries that follows from "to_improve", for \
a player of this age practising with a coach or a parent. Each entry has "when" (for example \
"Week 1"), "focus" (the area it works on), "drill" (the usual name of a well-known football \
drill), "how" (two sentences: set-up and what to coach), "minutes" (a number) and \
"video_search" (four to seven words someone would type into a video site to find a \
demonstration of that drill, including the age group if one is given). Every drill uses a ball and \
suits the age group; no running or fitness work without a ball. Do not give web addresses or \
name specific videos or channels.

"limits" says in two sentences what this assessment cannot tell."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["headline", "physical", "positioning", "movement", "on_the_ball", "strengths",
                 "to_improve", "moments_to_review", "attributes", "positions_to_try", "plan",
                 "limits"],
    "properties": {
        "headline": {"type": "string", "description": "One or two sentences: the overall picture."},
        "physical": {"type": "string"},
        "positioning": {"type": "string"},
        "movement": {"type": "string", "description": "Runs and movement off the ball."},
        "on_the_ball": {"type": "string"},
        "moments_to_review": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["time", "why"],
            "properties": {"time": {"type": "string"}, "why": {"type": "string"}}}},
        "strengths": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["point", "evidence"],
            "properties": {"point": {"type": "string"}, "evidence": {"type": "string"}}}},
        "to_improve": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["area", "why", "priority"],
            "properties": {"area": {"type": "string"}, "why": {"type": "string"},
                           "priority": {"type": "string", "description": "high, medium or low"}}}},
        "attributes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["attribute", "rating", "verdict"],
            "properties": {"attribute": {"type": "string"},
                           "rating": {"type": "string",
                                      "description": "strength, developing, needs work or unknown"},
                           "verdict": {"type": "string", "description": "A few words."}}}},
        "positions_to_try": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["position", "why"],
            "properties": {"position": {"type": "string"}, "why": {"type": "string"}}}},
        "plan": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["when", "focus", "drill", "how", "minutes", "video_search"],
            "properties": {"when": {"type": "string"}, "focus": {"type": "string"},
                           "drill": {"type": "string"}, "how": {"type": "string"},
                           "minutes": {"type": "string"},
                           "video_search": {"type": "string"}}}},
        "limits": {"type": "string", "description": "What this assessment cannot tell."},
    },
}


SHAPE = json.dumps({
    "headline": "...", "physical": "...", "positioning": "...", "movement": "...",
    "on_the_ball": "...", "moments_to_review": [{"time": "m:ss", "why": "..."}],
    "strengths": [{"point": "...", "evidence": "..."}],
    "to_improve": [{"area": "...", "why": "...", "priority": "high | medium | low"}],
    "attributes": [{"attribute": "...", "rating": "strength | developing | needs work | unknown",
                    "verdict": "..."}],
    "positions_to_try": [{"position": "...", "why": "..."}],
    "plan": [{"when": "Week 1", "focus": "...", "drill": "...", "how": "...", "minutes": "15",
              "video_search": "..."}],
    "limits": "..."}, indent=1)


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def facts(meta: dict, board: dict, moments: list) -> dict:
    """The figures the assessment is written from."""
    mv, fps = meta["movement"], meta["fps"]
    seconds = max(1, mv["followed_s"])
    runs = board["runs"]
    attack = board.get("attack", 1)
    directed = bool(board.get("directed"))
    kinds = {"forward": 0, "back toward own goal": 0, "across the pitch": 0}
    for r in runs:
        dx, dy = (r["to"][0] - r["from"][0]) * attack, r["to"][1] - r["from"][1]
        kinds["across the pitch" if abs(dy) > abs(dx) * 1.2
              else "forward" if dx > 0 else "back toward own goal"] += 1
    run_m = sum(r["length_m"] for r in runs)
    pace = {p["label"]: p["share"] for p in mv["pace"]}
    fast = pace.get("running", 0) + pace.get("sprinting", 0)
    touches = [m for m in moments if m.get("outcome") != "not a touch"]
    tagged = [m for m in touches if m.get("outcome")]
    near = [m["options"]["pressure_m"] for m in touches
            if m.get("options") and m["options"]["pressure_m"] is not None]
    zones = board.get("zones")
    pitch_from = board.get("pitch_from", "estimate")
    reliability = [
        "All distances, speeds and positions are estimates from a hand-held phone video.",
        f"The clip covers {mmss(seconds)} of play for this player.",
    ]
    if pitch_from == "estimate":
        reliability.append("The pitch was not marked, so shares of time by pitch area are unknown.")
    elif zones and board.get("width_from") in ("players", "format"):
        reliability.append(
            "The split by thirds along the pitch is measured against painted lines and is "
            "reliable. The far side of the pitch is not marked, so how much time the player spent "
            "on the left, in the centre or on the right is not known and is not given: do not "
            "judge width or positional discipline, and rate them unknown.")
    elif not zones:
        reliability.append(
            "Where the player was on the pitch (left, centre or right; which third) could not be "
            "measured reliably in this video and is not given. Say so once under positioning. Do "
            "not judge positioning, width or positional discipline, do not list them as a "
            "strength or as something to improve, rate them unknown, and do not suggest a "
            "position on that basis.")
    if not tagged:
        reliability.append("No moment on the ball has been tagged by the coach, so nothing is "
                           "known about what the player did with the ball.")
    out = {
        "player": {"position_given_by_coach": meta.get("position") or None,
                   "age_group": meta.get("age") or None,
                   "format": f"{meta.get('format', 7)}-a-side"},
        "clip_seconds_followed": seconds,
        "movement": {
            "distance_m": mv["distance_m"],
            "distance_per_minute_m": round(mv["distance_m"] / seconds * 60, 1),
            "top_speed_kmh_fastest_moment_not_average": mv["fastest_kmh"],
            "percent_of_time": {k: round(v * 100) for k, v in pace.items()},
            "seconds_running_or_sprinting": round(fast * seconds),
            "runs": len(runs),
            "one_run_every_seconds": round(seconds / len(runs), 1) if runs else None,
            "run_distance_m": round(run_m),
            "percent_of_distance_covered_in_runs": round(100 * run_m / max(1, mv["distance_m"])),
            "longest_run_m": round(max((r["length_m"] for r in runs), default=0)),
            "run_directions": kinds if directed else "unknown (direction of attack not set)",
        },
        "position": {
            "pitch_marked_from": pitch_from,
            "percent_of_time_across_the_pitch": dict(zip(
                ("left_channel", "centre_channel", "right_channel"),
                (round(v * 100) for v in zones["lanes"])))
            if zones and board.get("width_from") not in ("players", "format") else None,
            "percent_of_time_along_the_pitch": dict(zip(
                ("defending_third", "middle_third", "attacking_third"),
                (round(v * 100) for v in zones["thirds"]))) if zones else None,
        },
        "moments_on_the_ball": [{
            "time": mmss(m["frame"] / fps),
            "nearest_opponent_m": m["options"]["pressure_m"] if m.get("options") else None,
            "teammates_in_view": m["options"]["teammates"] if m.get("options") else None,
            "teammates_free": m["options"]["free"] if m.get("options") else None,
            "coach_tag": {k: m[k] for k in ("outcome", "decision", "result") if m.get(k)} or None,
        } for m in touches],
        "moments_where_a_choice_was_available": [
            {"time": mmss(m["frame"] / fps),
             "why": (f"{m['options']['free']} of {m['options']['teammates']} teammates looked free"
                     + (f", opponent {m['options']['pressure_m']} m away"
                        if m["options"]["pressure_m"] is not None else ""))}
            for m in touches if m.get("options") and (
                m["options"]["free"] >= 3 or (m["options"]["free"] >= 1
                                               and (m["options"]["pressure_m"] or 99) < 3.5))],
        "on_the_ball_summary": {
            "moments": len(touches),
            "one_moment_every_seconds": round(seconds / len(touches), 1) if touches else None,
            "average_distance_to_nearest_opponent_m": round(sum(near) / len(near), 1)
            if near else None,
            "moments_tagged_by_coach": len(tagged),
            "good_passes": sum(m.get("outcome") == "good pass" for m in touches),
            "bad_passes": sum(m.get("outcome") == "bad pass" for m in touches),
            "ball_lost": sum(m.get("outcome") == "lost ball" for m in touches),
            "good_decisions": sum(m.get("decision") == "good decision" for m in touches),
            "better_option_available": sum(m.get("decision") == "better option" for m in touches),
            "goals": sum(m.get("result") == "goal" for m in touches),
            "assists": sum(m.get("result") == "assist" for m in touches),
            "dangerous_attacks": sum(m.get("result") == "dangerous attack" for m in touches),
        },
        "reliability": reliability,
    }
    return out


def assess(figures: dict) -> dict:
    """The written assessment, from the local model or from Claude (see `backend`)."""
    use = backend()
    got = assess_local(figures, use["model"]) if use["where"] == "local" else assess_claude(figures)
    got["text"] = tidy(got["text"])
    got["where"] = use["where"]
    return got


def tidy(text: dict) -> dict:
    """Small local models do not always keep to the layout: make it safe to show."""
    if not isinstance(text, dict):
        raise RuntimeError("The model did not return an assessment in the expected layout.")
    out = {}
    for key, spec in SCHEMA["properties"].items():
        value = text.get(key)
        if spec["type"] == "string":
            out[key] = value if isinstance(value, str) else ""
        elif spec["items"]["type"] == "string":
            out[key] = [str(v) for v in value] if isinstance(value, list) else []
        else:
            need = spec["items"]["required"]
            out[key] = [{k: str(v.get(k, "")) for k in need}
                        for v in (value if isinstance(value, list) else []) if isinstance(v, dict)]
    if not out["headline"]:
        raise RuntimeError("The model returned an empty assessment; try again.")
    return out


def assess_local(figures: dict, model: str) -> dict:
    """Ask a model served by Ollama on this computer."""
    # Asked for in words, not with a schema: forcing a schema made the model pad with endless
    # blank lines. The reply is checked and tidied afterwards.
    body = {
        "model": model, "stream": False, "think": False,
        "options": {"temperature": 0.3, "num_ctx": 8192, "num_predict": 4500},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content":
                      "Figures for this player's clip:\n\n" + json.dumps(figures, indent=1)
                      + "\n\nReply with one JSON object and nothing else, in exactly this shape:\n"
                      + SHAPE}],
    }
    request = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=900) as reply:
            got = json.load(reply)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        if e.code == 404:
            raise RuntimeError(f"The local model '{model}' is not downloaded yet. In a terminal: "
                               f"ollama pull {model}") from e
        raise RuntimeError(f"The local model returned an error ({e.code}): {detail}") from e
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError("The local model is not running. Install Ollama, start it, and run "
                           f"`ollama pull {model}` once.") from e
    try:
        reply = got["message"]["content"]
        return {"text": json.loads(reply[reply.index("{"):reply.rindex("}") + 1]),
                "model": got.get("model", model)}
    except (KeyError, ValueError) as e:
        raise RuntimeError("The local model's answer could not be read; try again.") from e


def assess_claude(figures: dict) -> dict:
    """Ask Claude for the written assessment. Needs Anthropic credentials."""
    import anthropic

    try:
        client = anthropic.Anthropic()
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",        # if a safety check declines, another model answers
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=SYSTEM,
            messages=[{"role": "user", "content":
                       "Figures for this player's clip:\n\n" + json.dumps(figures, indent=1)}],
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError as e:
        raise RuntimeError(NO_KEY) from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Claude is rate-limiting this account; try again in a minute.") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude returned an error ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach Claude; check the internet connection.") from e
    except (anthropic.AnthropicError, TypeError) as e:    # no credentials found at all
        raise RuntimeError(NO_KEY) from e
    if message.stop_reason == "refusal":
        raise RuntimeError("Claude declined to write this assessment.")
    if message.stop_reason == "max_tokens":
        raise RuntimeError("The assessment was cut off; try again.")
    text = next(b.text for b in message.content if b.type == "text")
    return {"text": json.loads(text), "model": message.model}


NO_KEY = ("No Anthropic credentials found. Set ANTHROPIC_API_KEY in the terminal that starts "
          "the app (or sign in with `ant auth login`), then start the app again.")
