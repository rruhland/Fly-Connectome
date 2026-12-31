# CL2140 · How much recovery has this arm actually seen?

The 18 public recordings cover little of the rapid downward recovery used for repeated lifts. **Limiting recovery to the recorded 100 ms travel range reduced the worst interruption path on all 128 ordinary and higher simulated offers at 16/8.** The worst path still reached 59 mm. Three-lift runs rose from 13 to 15 at ordinary height but fell from 13 to nine on higher drops. More abrupt reversals, sensitivity to the scoring deadline and loss of earlier wins rule out promotion. Keep the recovery constraint as an offline training comparison.

[Plan](PROTOCOL.md) · [Coverage](pilot.json) · [Simulation](runs.json) · [Recovery constraint](RECOVERY.md) · [Scores](summary.json) · [Interruptions](interrupts.json) · [Decision](decision.csv)

## What the recordings establish

The original [Desk 65 data](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) contain 413 public readings from 18 activations. Compare each acknowledged pitch reference to the lowest reference on that axis in the previous 100 ms. Include the reference in force at the start of the interval. Negative generally lifts this paddle. Positive motion can recover space for another lift.

* Allowing an extra millisecond for latching, records 41–50 reached **18, 26 and 28 counts** of positive demand for shoulder, elbow and wrist. Only one of 205 later acknowledgments exceeded these maxima. It occurred 574 ms into recording 55. The combined maxima were 18, 28 and 28 counts.
* In the [CL2132 simulation](../cl2132_clock_power/README.md), the CL2130 learner exceeded those maxima in 100 ms **before contact three** on 3/17 successful pairs at 8/4, 51/52 at 12/6 and 67/67 at 16/8 across the two heights. This happened before every successful triple at the two larger profiles. The shoulder alone reached 56 counts of recovery at 16/8.
* More or less modeled viscous damping outside this range can fit the existing commands equally well. At each simulated millisecond on each axis use positive displacement D from the lowest accepted target in the preceding 100 ms. Scale damping by `1 ± 0.30 × clip(D / maximum − 1, 0, 1)`. This stress has no effect anywhere inside the range. The alternatives gave bitwise identical predictions to [CL2079](../cl2079_wrist_clock/README.md) on all 395 recorded consecutive intervals. On later records peak positive speeds from sampled position changes were 16.2, 26.4 and 15.3°/s measured vs 8.1, 21.9 and 13.2°/s predicted. The underlying motion uncertainty remains substantial.

## Does this uncertainty explain simulated success?

Each cell gives offers reaching one / two / three / four consecutive powered returns in **64 offers**, including waits and losses. All activated here. Begin at the second impact. A lift needs local upward blade speed above 50 mm/s and simultaneous rise and separation of at least 45 mm through expiry or two seconds. Zero eights. A higher offer adds 160 mm in simulation only. Profiles give maximum step and change of step in pitch encoder counts per simulated read.

| Height and profile | Original carry | More damping | Less damping | Recovery limited | Limited, reset |
|---|---:|---:|---:|---:|---:|
| Ordinary 8/4 | 35 / 1 / 0 / 0 | 35 / 1 / 0 / 0 | 35 / 1 / 0 / 0 | 35 / 1 / 0 / 0 | 36 / 1 / 0 / 0 |
| Ordinary 12/6 | 47 / 15 / 6 / 0 | 47 / 15 / 6 / 0 | 47 / 16 / 6 / 0 | 47 / 15 / 5 / 0 | 47 / 15 / 5 / 0 |
| Ordinary 16/8 | 54 / 29 / 13 / 6 | 55 / 29 / 13 / 6 | 54 / 29 / 12 / 6 | 53 / 28 / 15 / 5 | 54 / 28 / 14 / 5 |
| Higher 8/4 | 48 / 16 / 0 / 0 | 48 / 16 / 0 / 0 | 48 / 16 / 0 / 0 | 48 / 16 / 0 / 0 | 48 / 17 / 0 / 0 |
| Higher 12/6 | 47 / 37 / 12 / 5 | 47 / 37 / 13 / 5 | 47 / 37 / 13 / 5 | 47 / 37 / 11 / 4 | 47 / 38 / 9 / 4 |
| Higher 16/8 | 44 / 38 / 13 / 7 | 44 / 38 / 13 / 7 | 45 / 39 / 14 / 7 | 45 / 39 / 9 / 3 | 46 / 40 / 10 / 3 |

The damping change alone preserved all 119 original pairs and 43 of 44 triples at the two larger profiles in both alternatives. At higher 16/8 each law gave seven fours but only five of them were common. These particular stresses give little reason to attribute the original advantage to damping. They do not test every uncertain mechanism.

**A change to the public feedback.** The [recovery budget](../../scripts/continual/reverse_load140_budget.py) uses only the latest reference, timestamped past receipts and the acquired controller's direct joint change. Clamp positive change v so that v + max(0, v − allowed rate change) fits the remaining travel from the trailing 101 ms low. This reserves space to brake at the next read. The actual time of the next acknowledgment is unknown. Using the current observation time keeps the budget conservative. All 768 limited histories stayed inside this specific envelope. Replaying them under either alternative gave identical simulated paths. Every carry offer at 12/6 and 16/8 still issued at least one positive step above eight counts, beyond those in recordings 51–58.

* At 16/8 on ordinary drops the limiter gained two triples without losing one, while losing one opening, one pair and a net fourth. Requiring 50 mm instead reversed the triple result from 13 to 11. On higher drops it gained five triples but displaced nine. At 12/6 it lost one ordinary triple and gained three but displaced four higher. At 8/4 the totals tied across both panels and expiry travel declined, meeting the narrow follow-up screen. One higher pair gained and one displaced. No triple and no learning gain.
* **The apparent benefit of learning depended on the scoring cutoff.** Each installation started with identical acquired CL2130 weights, no face history and a fixed earlier curve. Only eligible attempts carried the nine learned optical response coefficients forward. Reset learned within each offer. Every first offer matched. With limited 12/6 on higher drops, carrying changed 51 issue histories and 51 subsequent encoder trajectories. It earned 11 triples vs nine reset with no displaced triples and one pair lost. Both gains occurred on the eighth offer, in groups [6](bounded-higher-6.json.gz) and [7](bounded-higher-7.json.gz), with 50.9 and 47.4 mm of simultaneous rise and separation. Both fourth impacts came after the final acknowledgment, by about 11 and 13 ms. Stop grading at the last acknowledgment on timing interruptions and both learners score nine. At ordinary 16/8 the limited carry gained two triples and lost one against reset. Leaving out the most favorable installation gives a net loss of one. The eight physical interpretations reuse releases and cannot establish replication.

## Motion and interruption

All distances below are 3D simulated blade-center path in mm over 500 ms. At expiry take the median across offers. For a surprise hold use each offer's worst receipt, then take the median and maximum over all its offers. Each cell gives original → limited with carry. Jerk divided by speed uses measured motion over a shared two-second 30 Hz grid in s⁻², including idle and retained periods.

| Height and profile | Expiry median | Surprise median | Surprise max | Measured jerk / speed |
|---|---:|---:|---:|---:|
| Ordinary 8/4 | 17.6 → 16.9 | 32.5 → 32.3 | 42.1 → 42.1 | 642 → 650 |
| Ordinary 12/6 | 29.7 → 28.6 | 49.5 → 42.5 | 65.2 → 52.9 | 623 → 659 |
| Ordinary 16/8 | 70.0 → 26.5 | 85.2 → 51.7 | 150.3 → 59.3 | 554 → 684 |
| Higher 8/4 | 20.4 → 19.2 | 37.8 → 37.2 | 41.3 → 41.1 | 575 → 588 |
| Higher 12/6 | 37.6 → 31.9 | 55.8 → 48.2 | 65.0 → 53.2 | 574 → 628 |
| Higher 16/8 | 65.7 → 28.3 | 86.3 → 55.6 | 155.6 → 56.4 | 515 → 670 |

[Interruption plan](INTERRUPTS.md) · [9,157 receipt branches](interrupts.json.gz). The worst path per offer improved on all 128 offers at 16/8, but worsened on nine at 12/6. The largest second-half-second path under the constraint was 4.1 mm. Ordinary 16/8 issued speed fell from .518 to .415 rad/s and measured speed from .514 to .378 rad/s. Issued jerk fell from 392 to 381 rad/s³, measured from 275 to 258. Abrupt measured reversals on shoulder, elbow and wrist went from 61, 146 and 88 to 69, 212 and 128. Pan and roll were held, with fixed gripper. Shorter travel alone cannot establish a smooth or safe stop.

**For physical transfer.** Offline practice can avoid this specific extrapolation without a powered attempt. Independent passive observations could constrain the ball response. Passive drops cannot establish how a powered joint responds to an unobserved command. The latter needs independently timed, already recorded comparable target and encoder changes plus visible blade motion, or separate authorized and attended evidence. There is no release permission, clearance check or physical verification here.

## Reproduce

Use the repository environment and public real-bouncing object in [the plan](PROTOCOL.md). Reissue uses [the scalar audit](../../scripts/continual/clock_power132_verify.py) and the same extra projection when limited. Actual receipts are checked separately. Replay verified 133,642 reads over 3,072 simulated offers with 4,608 dense field checks. CL2132 ordinary and higher carry histories matched in full. 268.34 CPU seconds across production timers excluding compiler children, exploratory checks and tests. No physical data beyond the public historical sources. No hardware or existing launcher, player or settings changes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
for part in reverse_load140 reverse_load140_panel reverse_load140_limited reverse_load140_score reverse_load140_holds
do
    taskset -c 0 .venv/bin/python -m scripts.continual."$part" || exit 1
done
taskset -c 0 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_reverse_load140.py
sha256sum --quiet -c artifacts/cl2140_reverse_load/files.sha256
```
