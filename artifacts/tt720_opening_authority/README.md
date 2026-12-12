# Can the approach change a failed opening?

**Earlier movements expanded the available repairs.** The nominal rehearsal model recognized 37/38 actual drive wins and all ten opening faults using either the recorded handoff or its own simulation of the approach. Median RMS joint error at handoff was 0.55 mrad.

Use the same 16 changes at three times on the ten misses. Four short and four sustained joint patterns in opposite pairs add ±0.16 to either the first ten TT553 commands, the following ten TT655 feedback drives, or both. Enforce the usual actuator limits. All variants start from the same public history. TT670 simulates each approach using the ten signed commands as a starting point. At cue +10 the cached optical sight initializes the ball and TT656 uses the simulated posture and live feedback within the model. Count a rescue when at least one variant was nominally legal on a modeled and actual miss.

| Intervention | Openings with an available repair / 10 |
|---|---:|
| Finish only | 4 |
| Approach only | 7 |
| Same adjustment in both phases | 7 |
| Any of these | 8 |

These are hindsight counts, and the two sets of seven differ. Indices 34, 40 and 45 admit an earlier repair and no late one. Index 23 has only a combined repair. The model cannot fix 16 or 27 within this action set. CPU time was 10.2 seconds after setup. [TT721](../tt721_opening_coach/README.md) tests actual native consequences after choosing one treatment per family using the nominal grades.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt720_opening_authority.py)

```bash
python -m scripts.experimental.tt720_opening_authority run
```
