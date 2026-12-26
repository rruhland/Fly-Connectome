# CL1559 · One optical update carried a loss into the next game

**The first seven returns of 5203 matched even though the players had different gains.** The first short camera history arrived on the eighth stroke. The rolling motor used its gain to revise the approach on read four. Replacing only that gain recovered the nominal return, whether or not the later center edit was present.

[Protocol](PROTOCOL.md) · [Actual prefixes](../../scripts/continual/crossing_cause.py) · [Native intervention](../../scripts/continual/crossing_cause_native.py) · [Scoring](../../scripts/continual/crossing_cause_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_crossing_cause.py)

## How the loss crossed starts

Replay the two histories of [CL1558](../cl1558_crossing_games/README.md) through the eighth cue on 5203. The rolling gain accumulates a cross product of the early optical revision with the later measured error and divides by one plus accumulated squared revision size. **Only one of ten contributions differed.** The previous start, 11867, had a successful second stroke with a changed movement. The third approach differed and both players missed. The last readable incoming packet still supplied a lesson before the outcome.

| Optical history | Third contribution to numerator / denominator | Gain entering 5203 | Gain on eighth cue |
|---|---:|---:|---:|
| Original | .58705 / .11396 | .62685 | 1.00765 |
| With center edits | .01510 / .00077 | .13244 | .61120 |

Dropping the differing lesson gives .59852 for either player. The stronger gain came from the original lesson. A general rule to skip lessons from failures has no support here. The seven intervening contributions matched exactly. All seven had more than four consecutive inward packets, so they did not use the gain. The eighth had three. Commands first differed eight reads before the center edit.

## Isolate gain and correction

Use the actual corrected-player prefix, identical to the original through the first changed rate. The only early substitution is the scalar gain. Recompute each motion from the first five camera packets and the current cue choice. Test the frozen [CL1552](../cl1552_crossing_edit/README.md) model-based intervention as a separate factor with its own encoder history. Hold the public forecast fixed at all heights.

| Eighth stroke of 5203 | Nominal | −1 mm | +1 mm |
|---|---|---|---|
| .61120, no edit | Fault | Fault | Fault |
| .61120, edit | Fault | Fault | Fault |
| 1.00765, no edit | Legal | Legal | Legal |
| 1.00765, edit | Legal | Fault | Legal |

In the full games the changed contact was closer to center (52.4 to 27.8 mm) but occurred 4.17 ms later. Forward exit speed fell from 3.915 to 3.382 m/s. These native measurements are for diagnosis only. The late correction still displaced a win at −1 mm under the larger gain.

## The other two changed scores

- On 5992 the fourth stroke changed directly through the edit. Contact time matched, distance fell 56.6 to 53.1 mm and forward exit speed rose 2.998 to 3.248 m/s. The nominal save survived +1 mm and failed at −1 mm for either gain.
- On 11938 the first change was on stroke two, which stayed legal. The next incoming horizontal bounce moved 225.8 mm. At this new third cue the edit restored contact but failed to earn a legal return, with and without height changes. Removing the current edit missed altogether. This does not separate recovery from the changed flight.

All 31 actual corrected approaches were captured. Native cuts reissued both choices at the same gain, with both gains only at the seven first differences. The original active branches matched on all 38 comparisons. Independent tape replay verified 228 trials. On corrected histories alone, removing the late edit reduced nominal contacts from 30 to 26 and legal returns from 23 to 22. Stable awards fell from 20 to 19 because a previous win on 11938 became vulnerable. None of the nominal gains on these corrected histories was stable. A sequence of isolated removals cannot reconstruct the other player's 24 returns.

Treat this as an assisted diagnostic of credit across games. Test future updates on the first later decision where the coefficient is actually used. Keep the previous lesson and compare a single write removal, a matched substitution and the complete original. Include later opponent changes and prior wins. No new policy or qualification.

## Reproduce

Use pinned CL1558 histories and committed trials for analysis. Rebuild in a disposable checkout with no generated CL1559 outputs. Recorded capture CPU 58.08 seconds, native comparisons 46.93 and scoring .29 after import. Including imports the three processes used 68.04, 57.04 and 6.99 CPU seconds.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_cause
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_cause_native
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_cause_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_crossing_cause.py
```
