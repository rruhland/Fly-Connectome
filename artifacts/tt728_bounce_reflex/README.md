# Delay the correction until the ball rises

At the first camera cue the projected crossing height disagreed with the projection at +10 by a median 1.035 m across the 96 TT724 openings. At +5, waiting to +6 if still descending or missing, the disagreement was 8.4 mm. The later estimate itself can be wrong. This comparison motivated an independent Astra proposal for a causal trigger after the bounce.

Use recursive least squares to learn two continuous preferences from paired practice grades on opposite approach pulses (3 vs 11 and 4 vs 12). Inputs are camera-based crossing time and location, lateral motion and the five joint tracking errors. Bound the combined pulse and end it before the usual +10 handoff. Freeze on the separate 48 TT727 openings. All variants use TT670 rehearsal. The cue comparator waits the same time but reads only the original cue.

| Movement | Legal | Saved | Lost |
|---|---:|---:|---:|
| Drive | 38 | 0 | 0 |
| Bounce features | 42 | 4 | 0 |
| Cue features | 40 | 3 | 1 |
| Best fixed practice pulse | 38 | 4 | 4 |
| Shuffled practice | 38 | 3 | 3 |

The unchanged simulation matched 45 physical labels. All criteria passed for a [native check](../tt729_bounce_native/README.md). This study did not instrument CPU time. [Fit and timing error](fit.json)

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt728_bounce_reflex.py)

```bash
python -m scripts.experimental.tt728_bounce_reflex train
python -m scripts.experimental.tt728_bounce_reflex run
```
