"""A written assessment of one player's clip, from the measured numbers.

`facts` turns the analysis into plain figures (all arithmetic is done here, so
the model never has to read a chart or add anything up); `assess` asks Claude
to write the assessment from them. Nothing but those figures is sent: no video,
no pictures, no name.
"""

from __future__ import annotations

import json

MODEL = "claude-opus-5-5"

SYSTEM = """You write short player assessments for a grassroots football coach, from figures \
that a video-analysis tool measured on one clip of one player.

Who reads it: the coach, and often the player's parent. They want to know what the clip shows, \
what to look at again in the video, and what to work on in training. Write plainly, in full \
sentences, for someone who does not know analytics terms. Refer to the player as "the player".

What the figures are worth:
- Everything under "movement" and "position" is estimated from a hand-held phone video. Distances \
and speeds are good to a few metres or a few km/h. Position across the pitch (wing versus centre) \
is the least reliable figure. Treat the notes in "reliability" as binding: where they say a figure \
is uncertain, say so in the same sentence that uses it, and do not build a firm conclusion on it.
- "moments_on_the_ball" lists the moments the tool found. For each, "nearest_opponent_m" and \
"teammates_free" describe what was around the player; they do not say what the player did. What \
he did is only known where "coach_tag" is filled in. Where it is empty, technique, passing and \
decision-making are unknown: say so, and never infer them.
- Counts of passes, decisions, goals and assists come only from the coach's tags. Zero with no \
tags means "not recorded", not "none".
- The clip is short. Judge what it shows and say what a longer sample would be needed for. Do not \
rate talent or potential.

Use only the figures given; do not invent or recompute numbers. If an age group is given, read \
speed and distance against that age; if it is not, do not guess one. Keep each text field to two \
to four sentences. The moments to review should be the ones where the figures suggest a real \
choice was available (several free teammates, or pressure with a free teammate), with the reason."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["headline", "physical", "positioning", "movement", "on_the_ball",
                 "moments_to_review", "attributes", "positions_to_try", "training_priorities",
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
        "attributes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["attribute", "verdict"],
            "properties": {"attribute": {"type": "string"},
                           "verdict": {"type": "string", "description": "A few words."}}}},
        "positions_to_try": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["position", "why"],
            "properties": {"position": {"type": "string"}, "why": {"type": "string"}}}},
        "training_priorities": {"type": "array", "items": {"type": "string"}},
        "limits": {"type": "string", "description": "What this assessment cannot tell."},
    },
}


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
    elif pitch_from == "goals":
        reliability.append("Only the two goals were marked; the pitch width is assumed, so the "
                           "split between wings and centre is uncertain.")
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
            "top_speed_kmh": mv["fastest_kmh"],
            "share_of_time": {k: round(v, 3) for k, v in pace.items()},
            "seconds_running_or_sprinting": round(fast * seconds),
            "runs": len(runs),
            "seconds_per_run": round(seconds / len(runs), 1) if runs else None,
            "run_distance_m": round(run_m),
            "run_share_of_distance": round(run_m / max(1, mv["distance_m"]), 2),
            "longest_run_m": round(max((r["length_m"] for r in runs), default=0)),
            "run_directions": kinds if directed else "unknown (direction of attack not set)",
        },
        "position": {
            "pitch_marked_from": pitch_from,
            "share_of_time_left_centre_right": zones["lanes"] if zones else None,
            "share_of_time_defending_middle_attacking_third": zones["thirds"] if zones else None,
        },
        "moments_on_the_ball": [{
            "time": mmss(m["frame"] / fps),
            "nearest_opponent_m": m["options"]["pressure_m"] if m.get("options") else None,
            "teammates_in_view": m["options"]["teammates"] if m.get("options") else None,
            "teammates_free": m["options"]["free"] if m.get("options") else None,
            "coach_tag": {k: m[k] for k in ("outcome", "decision", "result") if m.get(k)} or None,
        } for m in touches],
        "on_the_ball_summary": {
            "moments": len(touches),
            "seconds_per_moment": round(seconds / len(touches), 1) if touches else None,
            "average_nearest_opponent_m": round(sum(near) / len(near), 1) if near else None,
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
