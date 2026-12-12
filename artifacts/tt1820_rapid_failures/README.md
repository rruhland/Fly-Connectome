# Why low shots and short departures need different practice

The earliest public [flight estimate](../../scripts/experimental/tt1730_approach_history.py) put 42 of 214 earned arrivals below one metre at y = −1.53 m. On those, the learner returned **6/42**. It returned **107/172** on the rest. This is a retrospective partition of the nine TT1781 panels. The projection is a cue, with a gravity and bounce approximation, and can diverge from the eventual contact height.

| Earned shots | Legal | No contact | Rim loss | Interior loss |
|---|---:|---:|---:|---:|
| Projected below 1 m | 6 | 10 | 16 | 10 |
| Other | 107 | 8 | 15 | 42 |
| All | 113 | 18 | 31 | 52 |

The [contact reconstruction](../../scripts/experimental/tt1820_rapid_failures.py) uses the TT1065 optical arm model and interpolates encoder samples to the last step before touch. Six recordings ended before the next encoder sample. For those the estimate extrapolates at most a quarter of one control. A projected offset exceeding the 76 mm radius is marked as a rim contact. Three such contacts earned legal returns. Among 52 interior losses the actual referee reported 36 own-half landings. The additional labels in [the archive](summary.json) use a rough gravity-only continuation and net events for a direction diagnostic. Use the terminal field to count own-half losses.

[TT1860](../tt1860_exchange_effect/README.md) found no prediction gain from adding the preceding stroke and recovery to the current optical information. The player earned 19/50 when several dimensions changed in each of two successive transitions. [TT1871](../tt1870_lag_memory/README.md) found close matches to the standard archive on 59/75 fast wings using optics and just 30/75 when matching body state as well. Returns were 18/30 covered vs 7/45 uncovered.

## Low-stroke practice

[TT1821](../tt1821_low_flights/protocol.json) reconstructed onset snapshots for all 18 lower arrivals in the first five panels and reused 24 later trials. [TT1822](../tt1822_low_swing/summary.json) compared 32 coordinated swings with 32 equally seeded TT1550 programs. The new movement lowers shoulder and elbow toward their joint limits, uses optical position to set the pan and roll angles, and accelerates the base outward near arrival. Training chooses by awards minus displaced wins. The low sweep scored 4/18 vs 1 prior in training, then 1/24 vs 5 prior. The generic winner also scored 1/24. With perfect hindsight the 32 new programs could rescue seven of 19 later faults, versus two with generic movements.

After seeing these trials, we restricted the sweep to projected widths ≥30 cm and trained again on all 23 such shots from both sets. Program 4 earned 7/23 vs 3/23 and retained the three wins. This post hoc training result motivated a [new 12-start test](../tt1823_low_games/protocol.json). Each player kept separate ongoing TT994 updates from the same starting state. The fixed stroke got no further training. It took over only after a prior legal arm return in that point. Serves never count and only an arm fault ends a streak.

## Fresh games with TT1850

**Retire the low sweep.** Each role scored 2, 4, 1, 1, 1, 2, 1, 1, 0, 3, 6, 2. Median 1.5, total 24, one immediate failure. The [audit](../tt1824_low_audit/summary.json) verified identical histories through each of three intervention onsets on 5782, 4667 and 13687. All three failed in both roles. In each role all six projected low shots failed. All 7,763 commands passed native replay.

| Actual opportunities, same counts in both roles | Legal / opportunities |
|---|---:|
| Opponent answers | 24/24 |
| Arm returns on earned follow-ups | 13/24 |
| Multiple changes at bounce | 9/18 |
| Consecutive multiple changes at bounce | 4/8 |
| Opposite wings at receive line | 6/9 |
| Fast left and right | 2/2 and 2/5 |
| Depth ≥1.10 m | 0/2 |

The middle 80% of measured receive-line heights ran from 0.833 to 1.149 m. Lateral position ran from −0.345 to +0.319 m, pace from 2.31 to 4.46 m/s. Two deep arrivals lacked that line measurement. Median interval between far contacts was 1.68 seconds. No transition repeated all five dimensions within the TT1544 change thresholds. Three brush fallbacks, 13 special and eight ordinary. These measurements do not qualify full spatial coverage.

[TT1850](../tt1853_net_audit/README.md) used its new defense once per role on the same 12946 net deflection. The [original TT1366 replay](../tt1826_short_net_check/summary.json) **also answered legally** from the same incoming prefix. The new reply earned a timed TT256 certificate. This is a changed physical reply, with no evidence of improved reliability on this fresh panel.

## A distinct target for interior contacts

The [TT1825 diagnostic](../tt1825_departure_limits/summary.json) retained the measured departure position and spin and altered the ball velocity change during collision. The native isolated bounce check correctly classified all 52 interior failures and 108/110 interior wins. It rejects net touches and omits robot geometry. Exclude the two disagreements. On 36 own-half losses, varying only impulse elevation gave a possible clear return on 11, increasing only impulse magnitude on 22, and jointly varying them on 35. A single −8° and +1.5 m/s adjustment worked on 33/36 but retained only 76/108 matched wins. This is an artificial departure sensitivity test. It supplies no evidence that a particular joint movement can generate those impulses or keep spin unchanged.

[Practice code](../../scripts/experimental/tt1822_low_swing.py) · [Games](../../scripts/experimental/tt1823_low_games.py) · [Audit](../../scripts/experimental/tt1824_low_audit.py) · [Flight diagnostic](../../scripts/experimental/tt1825_departure_limits.py) · [Net comparison](../../scripts/experimental/tt1826_short_net_check.py) · [Tests](../../tests/test_tt1820_rapid.py)

Recheck the saved receipts with separate interpreters.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1822_low_swing summarize
.venv/bin/python -m scripts.experimental.tt1823_low_games verify prior
.venv/bin/python -m scripts.experimental.tt1823_low_games verify fixed
.venv/bin/python -m scripts.experimental.tt1824_low_audit
.venv/bin/python -m scripts.experimental.tt1825_departure_limits run 0
.venv/bin/python -m scripts.experimental.tt1826_short_net_check
```
