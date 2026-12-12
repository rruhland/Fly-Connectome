# Learn the next movement from any incoming sighting

Only 13 of 960 TT476 successful examples had more than 8.5 projected controls remaining to y = −1.53 at cue +10. The previous TT742 controller stores separate examples for each time since onset. On a slow incoming shot, the late movement can run out before the arm reaches the ball.

For each previous movement start at cue +3 and collect all consecutive approaching sightings through +20, stopping at loss of visibility or reversal. The result is 14,856 examples of what happened over the next ten controls. Each target encodes five direct rates plus TT655's feedback matrix times the demonstrated body state. The key consists of projected time, position in x and z and velocity at the receive line, using a short gravity-only estimate. Pool all movement phases. The same weighted local linear regression as TT742 uses the 80 nearest keys.

At cue +6, if the current sighting projects more than 12.2 ticks remaining, activate this movement. Read the first rate vector again from each new observation. Starting at cue +10, when projected time remaining drops to 6.5 controls or at cue +20, take all ten commands from the current reading and apply the TT754 bounded height correction once. Subtract feedback on the actual body state at each step and enforce the original joint limits. The gripper stays fixed. No search over alternatives, current teacher, backpropagation or simulator input is required.

The slow threshold was chosen after inspecting timing on these historical panels. Nominal TT670 and TT656 rehearsal started from +6 on the intervention arms with encoder propagation and archived optical inputs. The original control used the measured body at +10. No TT765 coaching examples or grades entered the fit.

| Rehearsal on all 34 triggered approaches | TT595 closing | TT615 | Total |
|---|---:|---:|---:|
| Original TT754 | 5/15 | 6/19 | 11/34 |
| Original preparation, then wait, new finish | 11/15 | 12/19 | 23/34 |
| New preparation, original finish at release | 8/15 | 12/19 | 20/34 |
| New preparation and finish | 13/15 | 15/19 | 28/34 |

The deployed combination gained 17 nominal wins with no modeled loss. The actual original made 15, with 30/34 label agreement. [TT767](../tt767_slow_live/README.md) tests live execution. Fit took 2.28 CPU seconds and grading 4.88 after setup.

[Protocol](protocol.json) · [Fit](fit.json) · [Bank](field.npz) · [Grades](summary.json) · [Code](../../scripts/experimental/tt766_continuous_drive.py)

```bash
python -m scripts.experimental.tt766_continuous_drive fit
python -m scripts.experimental.tt766_continuous_drive run
```
