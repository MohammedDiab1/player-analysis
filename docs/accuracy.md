# Accuracy and limits

## Events

Scored against the hand-labelled [Metrica sample games](https://github.com/metrica-sports/sample-data).
Thresholds were tuned on game 1; the numbers below are the first half of game 2.

| | Precision | Recall |
|---|---|---|
| Passes | 92% | 83% |
| Turnovers (both players right) | 49% | 54% |

With 0.3 m of position noise added: passes 91% / 86%, turnovers 36% / 49%.

These figures predate the direction-change touch rule, which was only checked
on game 1 (turnover F1 0.64 to 0.67). Re-run to get current numbers:

```bash
player-analysis validate-events --game 2
player-analysis validate-events --game 2 --noise 0.3 --fragment 30
```

## Track re-linking

With tracks cut every 30 seconds on average and 0.3 m noise, 92% of breaks are
repaired and 93% of joins are correct. With cuts every 10 seconds, 76% are
repaired.

## Options model

On game 2, the player who really received the pass is the model's top option
40% of the time and in its top three 72% (chance: 9% and 27%).

```bash
player-analysis validate-options --game 2
```

This measures agreement with what players did, not whether the recommendation
was right; no data here says what the best option truly was.

## Known limits

- Turnovers are only about half right.
- A ball in the air is mapped to the wrong ground position.
- Only players visible in the frame are known, so options off-screen are missed.
- The safety number is conservative (completed passes average 61 out of 100),
  and threat is a simple distance-to-goal formula. A "better option" verdict is
  a prompt for discussion, not a ruling.
- Thresholds and speeds are set for adult 11-a-side play.
- Carry, shot and "lost the ball" graphics have not been checked on video.
- Youth and small-sided footage (`--detector generic`) is work in progress.
