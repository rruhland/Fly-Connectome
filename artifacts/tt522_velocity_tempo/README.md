# TT522 · Change attained movement tempo instead of supplying a face target

This experiment asks whether TT503 can rescue physical short/long faults by directly altering the velocity of the movement its board is already making. TT470 used intended rate, actuator tracking lag and observed per-joint rate as additive basis features on another actor. TT475 and TT482 generated corrections in combinations of forward, upward and rotational coordinates. TT511/TT516 explicitly supplied a different nominal desired pose. TT522 instead keeps TT503's full instantaneous desired pose calculation and briefly adds or removes drive on **one** measured, coupled five-joint motion ray. There is no added pose target, orientation request, planned action, or learned choice at deployment.

The correction direction is a one-pole filter of actual successive encoder displacements, adjusted for the drive stride. A public calibrated blade map and optical incoming velocity allow the pulse only during an observed inbound approach and when the blade is currently moving toward that ball. One scalar feasibility clamp preserves the signed correction along the **entire** ray, stays within the ordinary joint-reference and `±.8` normalized command limits, and leaves the gripper unchanged. One saturated or near-railed coordinate can therefore restrict the whole correction. That is intentional and measured. The algebra is not equivalent to multiplying the nominal issued command per joint, because it follows the already achieved body movement rather than the actuator request.

Two fixed signs (brake `−.22`, boost `+.22`) and zero are tried once each in a sealed randomized order per arrival. The frozen ten natural arrivals include four short failures, two long failures, and four originally paid controls. Both original compact/lateral widths appear. The paying controls comprise two actual left contacts and two actual right contacts. The six failures include positions on both wings and mainly middle short arrivals. Sources were already used for TT516, so these are **retrospective development targets**, not independent held games. Each role starts after the same exact prior controller commands and actual native ball, then goes until the next own receipt resolves, native terminal, or the unchanged paired limit. The correction is off during the following ordinary own return.

The control keeps the desired-pose law fixed, not the achieved path. A changed signed command changes the integrated real reference, encoders, and thereby later unmodified TT503 queries. An intended increase in drive along the current measured ray does not prove an increase in blade approach speed at contact. Proof compares the separate actual signed commands, requested and available scalar drive, body positions and velocities at the same native clock, and actual contact timing and position. Geometry is evaluator-only; no native pose, event time, or ball solver entered control. Legal referee returns keep full credit, including if the far opponent does not answer. Powered reply and next own credit are reported separately.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt522_velocity_tempo run --cores 2 4
python -m pytest -q tests/test_tt522_velocity_tempo.py
```

`protocol.json` freezes the ten arrivals, actuator, bounds, and source pins. `tapes/*.json.gz` holds full actual branches, public commands, optional observed departure, evaluator-only quantities, and official returns. Completed shard files are reused. A zero-dose branch reproduces all TT516 original signed controls, public packets, native events and placements.

## Physical outcome

All ten actual arrivals remained exact between branches. All contacts still occurred. No sign met the registered requirement to restore two distinct misses with powered replies, preserve the paid controls, and earn another own return. There was no risk tuning, magnitude sweep, held contrast, or fresh full-game launch.

| Fixed signed correction | Original receipt pays | Corrected receipt pays | Far answers | Following own pays | New powered / lost original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero | 4 | 4 | 4 | 4 | 0 / 0 |
| Brake −.22 | 4 | 5 | 5 | 5 | 1 / 0 |
| Boost +.22 | 4 | 4 | 4 | 3 | 0 / 0 |

The brake recovered the exact received ball `15571/3`, a compact long fault. The far opponent actually answered and unassisted TT503 returned the next ball legally. It kept the four previously paid controls on both wings, including all four following official returns. The boost lost the following ordinary legal return of `12419/0` despite retaining its initial legal return and powered answer. The changed first outgoing ball altered later play, so that later fault is not proof of forgetting the identical next incoming ball. Both signs failed on all four original short faults, and neither saved the other long case `13066/3`.

The boost was reduced to less than half its requested scalar on **79/93** active clocks versus **37/92** for braking. It materially changed only 14 actuator clocks (over .025 normalized command) versus 55 for braking. On four arrivals the boost made no material signed action or independently measured approach-rate difference. A common bound preserves the correction direction but gives weak authority if even one joint already saturates. Increasing the limit would test a different actuator, not justify a score claim from this one.

On the actual long rescue, the collision occurred at the **same physical clock** and contact location shifted about **1.38 mm**. Blade velocity projected onto the incoming cue's opposing ray fell **0.123 m/s** at that clock, but its native face direction also changed **2.54°**. The short departing optical track showed forward **4.73→4.22 m/s** and upward **1.03→0.70 m/s**. This is not evidence for a pure velocity intervention. The TT516 `−.02` face build independently saved the same original long ball, but with about **4.76 m/s forward** and **0.32 m/s upward** on its outward track, and contact 6.25 ms earlier than stock. The two earned movements both reduced observed lift, not both forward speed. Braking also produced a larger near-contact approach component than stock on six of ten arrivals, despite its local sign. The adaptive body's achieved effect matters more than the sign of a requested gain.

The acquisition used 30 actual branches and about **106.8 CPU seconds**, including their exact roll-ins. A separate signed-action-only replay reissued the rescue, original paid preservation, and continuation loss under 14,505 CAD samples with zero penetrations. It took about 20.8 CPU seconds. Every recorded physical event and placement, including following credit, matched. [Matched results](results.json) · [Independent native replay](native-witness.json)

**Decision.** Keep the original TT503. The new branch supplies one additional causal example of what can work on a real long ball, but it gives neither an effective general boost nor evidence that braking transfers. Do not fold raw signed tempo into a learned action table as if it reliably identified impact speed. The more informative next step is to use observed heading/lift and actually attained motion to distinguish useful outcomes across new motions, or change how the actuator allocates feasible motion. Another sweep of the same gain would not distinguish them.
