# Preserving the outgoing flight after changing posture

**Stop both reflexes.** With the original handoff posture supplied, changing preparation from the pupil's to the TT669 prior spoiled 14 of 133 nominally legal TT655 finishes on TT568. The two learned corrections each reduced average departure error by just over 2%. Neither reached the required 15% reduction or four net recoveries.

| After changing preparation | Retained / 133 | Gains | Losses | Capped departure error, m/s | Legal / all 148 |
|---|---:|---:|---:|---:|---:|
| Same drive and live feedback | 119 | 0 | 0 | 0.836 | 126 |
| Match joint movement at six ticks | 122 | 6 | 3 | 0.818 | 129 |
| Match outgoing velocity | 118 | 1 | 2 | 0.819 | 125 |
| Reverse velocity correction | 121 | 2 | 0 | 0.866 | 129 |

Each of the 620 earlier TT678 windows supplies four nominal trials. Compare the original finish, a different preparation and two opposite changes to the first six feedback drives after that preparation. Use 1,718 matched departures, including faults, to estimate how changes in the handoff posture and in two three-tick commands affect velocity. The comparison uses 1,857 matched six-tick encoder readings. Compile each response into one matrix that maps the initial body difference to a bounded drive change. No planning at execution. Missing departures cost the same as a 3 m/s error. Nominal rehearsal took 71.7 CPU seconds for training and 19.7 for testing.

The two fits exclude TT568 and TT571 parent games. The test supplies the public state reached with the original preparation to isolate this mechanism. A real controller would have to predict that target. This tests a common linear response across strokes. An independent review suggested transferring departures via the contact geometry, which remains a separate hypothesis. No TT571 evaluation or live play.

[Protocol](protocol.json) · [Training](fit.json) · [Results](practice.json) · [Implementation](../../scripts/experimental/tt685_effect_reflex.py)

```bash
python -m scripts.experimental.tt685_effect_reflex design
for mode in train practice; do
    for i in 0 1 2 3; do python -m scripts.experimental.tt685_effect_reflex "$mode" "$i" & done
    wait
    python -m scripts.experimental.tt685_effect_reflex "$mode"
done
```
