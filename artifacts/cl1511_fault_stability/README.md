# CL1511 · A millimeter erased each direct advantage at least once

[Protocol](PROTOCOL.md) · [Native replay](../../scripts/continual/fault_stability.py) · [Tests](../../tests/test_fault_stability.py) · [Previous comparison](../cl1509_fault_reissue/README.md)

**One of the three successful updated strokes still won at all three heights. None of the three beat deletion of the last observation at all three heights.** The one lost opening also failed to show a consistent penalty. These four cases were selected for a change at nominal height. They cannot estimate net wins on a broader population.

Keep the native launch, every previous command, camera packet, joint observation and the optical learner's history. Obtain the current bounded command, then shift the ball center vertically just before applying it. Render every later observation afresh, retaining optical revision and recovery on each branch. With zero shift, all eight trajectories, fractions and awards reproduced. The hashes cover five encoder positions and five rates at each read until that shot resolves.

Each cell below gives the legal awards as **retained / omitted** for the last impulse observation. One means legal. The final column gives the corresponding nominal forward exit speeds in m/s.

| Launch | Last observation | −1 mm | Nominal | +1 mm | Forward, nominal |
|---|---|---|---|---|---|
| [3456 first](case-0.json) | Prior fault | 0 / 1 | 1 / 0 | 1 / 0 | 3.403 / 3.063 |
| [8806 first](case-2.json) | Prior fault | 0 / 0 | 1 / 0 | 0 / 0 | 3.584 / 3.181 |
| [15518 second](case-3.json) | Prior win | 1 / 1 | 1 / 0 | 1 / 0 | 3.463 / 3.174 |
| [15766 first](case-1.json) | Prior fault | 0 / 0 | 0 / 1 | 1 / 1 | 3.078 / 3.515 |

On all three nominal saves the first contact with the retained update was exactly ⅛ of a 60 Hz control interval later than without it, about 2.08 ms. On 15518 the same difference persisted at all heights, and the retained version delivered an extra .29 m/s forward each time. On 8806 the timing difference disappeared on both shifted flights and the forward speed advantage fell below .01 m/s. The nominal loss on 15766 occurred at equal recorded contact times. Timing alone does not explain the outcomes.

A useful follow-up is to separate changes in signed drive and face angle from changes in the first sampled contact depth. Inspect those quantities in the evaluator with matched commands. Test sensitivity to the numerical integration interval using identical physical time and actuation in a separate diagnostic. Preserve native settings and scoring for every milestone. The learner must never receive the depth or simulator clock phase.

The successful replays used 106.48 recorded CPU seconds, excluding compilation and an initial stopped run with an incomplete motion log field. With the native environment, recreate without these four generated files in a disposable checkout.

```sh
python -m scripts.continual.native_batch fault_stability 0 1 2 3
python -m pytest -q tests/test_fault_stability.py
```
