# CL1863 · Did learning the effect of the last movement improve the next one?

**No.** On 24 new simulated offers, using the previous outcome earned 37 powered lifts, against 39 always using landing and 44 always using cyclic feedback. The latter gave three runs reaching four, two reaching five, and a lower minimum count under small changes to arrival time. Keep the [landing player](../cl1813_repeat_land/README.md).

**Every one of the five blank openings was inactive under both alternatives.** In a [post hoc check](activation.json.gz) the wrist lost continuity while both marks were present. The first allowed side reading occurred at .200 s on all five, between 1.7 and 21.7 ms before first contact. The wrist mark was 21–32 ms newer than the side mark. Horizontal displacement since the held lock jumped from .51–.95 to 1.45–1.59 ball radii, beyond the existing 1.25 check. It stayed under .62 at clearance on all 19 activated releases. The [diagnosis](../../scripts/continual/arc_choice_activation.py) identifies the check that failed. It does not establish whether the camera clock, apparent geometry or an incorrect match was responsible. No change to activation or safety.

## How the learner used earlier experience

Run six histories A,A,B,A with new damped servo responses and changing grip, spin, drift, release height and time. In two histories B changes the ball, in two it changes the arm, in two it changes both. Both direct players use earlier table and bounce experience and automatic Ready. Landing uses a learned response to the forecast arrival. The [governed player](../cl1818_cycle_reserve/README.md) can enter cyclic feedback, with limits on how quickly the cycle advances. Each updates its estimate of its movement while playing.

The [archive](memory.json.gz) came from [earlier paired simulations](../cl1853_visible_clearance/README.md). Store the observed effect of each alternative on a previous release alongside the difference in the two estimated power counts on the following matched release. The archive has 88 examples from 44 paired arrivals. Only camera and body data enter [fitting](../../scripts/continual/arc_choice_fit.py). The action value for a new preparation comes from a weighted average of the ten nearest examples. Context includes prior action, public body response and starting pose, their changes since the last match, visible rises, velocity and outcome. No network or backpropagation.

The archive stays fixed. Online learning adds one episode for the chosen action after each release. If a previous observation matches the current Ready measurements, query the archive and use cyclic feedback for an estimated advantage over .05 powers. Otherwise use landing. Only the learner's own selected observations enter memory. Each history starts empty. The [locked test](EVALUATION.md) uses two separately simulated branches with identical public observations until their first different command. The [verifier](../../scripts/continual/arc_choice_score.py) checks every command, encoder path, contact and timing minimum. All eight no-release trials stayed inactive.

## Behavior and quality

An award requires a rise ≥45 mm and upward paddle velocity >50 mm/s from the second contact onward before expiry. High raises the height to 50 mm. Minima sum the lowest score per offer over 13 correlated timing shifts within ±10 ms. Score by slot includes blanks. Turns are measured / issued rapid pitch turns in the common active window. Matched jerk divided by speed uses all five axes and duration weighting.

| Choice | Powers / high | Slot totals | Minima 45 / 50 | Turns | Measured jerk per speed |
|---|---|---|---|---|---|
| Landing | 39 / 38 | 10 10 10 9 | 38 / 38 | 19 / 17 | 492 |
| Cyclic | 44 / 42 | 14 9 10 11 | 33 / 32 | 15 / 24 | 548 |
| Learned | 37 / 36 | 10 9 10 8 | 30 / 30 | 21 / 18 | 517 |
| Earlier clearance rule | 38 / 38 | 10 10 10 8 | 36 / 36 | 20 / 16 | 502 |
| Ignore previous outcome | 37 / 36 | 10 9 10 8 | 32 / 32 | 22 / 16 | 512 |
| Remove speed from reward | 36 / 36 | 10 9 10 7 | 30 / 30 | 20 / 17 | 515 |

Eleven offers had a matching earlier lesson. The learned policy changed six movements, earning zero extra powers and losing two. Ignoring which body supplied the lesson or reversing the preceding action label reproduced all six choices. The height ablation retains a speed-derived optical ratio but removes the direct speed feature and requirement for the award. The reported optical mean absolute error always refers to [CL1862](../cl1862_arc_balance/README.md) combined scoring on the selected trajectories. It was .167 for learning vs .083 for landing.

At one, two, three, four and eight powers, landing reached 19, 12, 8, 0, 0, memory 19, 12, 6, 0, 0, cyclic 19, 13, 7, 3, 0. Medians 1.5, 1.5 and 2. Cyclic earned nine and displaced four versus landing. Its advantage shrank to one omitting the best history. Mean measured speed in °/s was 19.26, 19.32 and 19.82 respectively. Only eight tails had the full 500 ms record on both alternatives. Their mean post-expiry travel was .419°, .467° and .523°. No gain on all criteria.

A censored rise count describes the observed prefix. Subtracting two prefixes can give an incorrect lesson even when both prefixes are accurate. See the [uncertainty check](../cl1865_arc_bounds/README.md). This study uses new starts in an existing simulation family. Neither real play nor transfer without bounce practice is established.

[Inputs](lock.json) · [Generation](../../scripts/continual/arc_choice_play.py) · [Hold adapter](HOLD.md) · [Additional dependencies](receipt.json.gz). Recorded CPU 420.74 s for fitting, simulation, grading and activation audit. Excludes the first case smoke check and startup failures. The following regeneration recreates the archive and lock together because recorded CPU time is part of the archive. Keep EVALUATION.md and HOLD.md.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/arc_choice.py) · [Tests](../../tests/test_arc_choice.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.arc_choice_fit
.venv/bin/python -m scripts.continual.arc_choice_score lock
.venv/bin/python -m scripts.continual.arc_choice_hold
.venv/bin/python -m scripts.continual.arc_choice_hold verify
.venv/bin/python -m scripts.continual.arc_choice_activation
.venv/bin/python -m pytest -q tests/test_arc_choice.py
```
