# TT567 — Can compensating local actuator delay rescue a return?

The servo changed real racket motion and preserved two answered controls, but did not convert any of six playable faults. Stop this route at one fixed actuator-lead treatment. Do not use it as a general change to the direct player. These were exact physical comparisons on reached balls, not normal-prevalence points or an independent whole-game assessment.

## What changes

TT564's outward-flight pose hold nearly vanished by the actual next arrival. TT567 instead makes a late encoder-based correction to the existing TT503 direct movement. It does not ask for a different racket target, fixed stroke, or signed forward boost. At the current observed ball/body approach, an empirical TT545 joint-response model predicts the next encoder increment under the current stock command, then one more increment under mechanically feasible continuation of that same command. A damped inverse attempts to bring 60% of their difference one control earlier. This can brake a decaying movement as well as advance an accelerating one. The maximum requested correction is 0.24 in normalized joint-command L2 before the usual command and actuator bounds.

Every clock recomputes from the actual encoders and issued servo reference. An optical relative-motion window about 43–215 ms before blade approach, with a smooth envelope, gates the change. The window is a public geometric cue, not a known impact time. TT503 remains the direct mover. Neither TT478's internal forecast, a planned stroke, nor referee signals select or calculate this correction. The physical comparison harness freezes treatment at the focal legally settled receive so the next reply has unaltered TT503, and uses native data only to audit equivalence, motion, and results.

This is different from TT522's boost/brake along attained joint velocity (one exposed long receive repaired, no short repair), and earlier face/reference changes such as TT511 and TT534. TT545 learned the locally predictable plant from 336 physical control transitions, but its independent requested task-axis targets did not get enough reliable joint authority. TT567 uses that plant fit without prescribing new task-axis targets or fitting any score labels. TT482 learned pulse choices by rally reward and TT498 attempted longer-horizon outcome ranking. Here the question is narrower: does realizing more of the existing movement sooner fix an actual fault?

## Frozen preflight and native test

The learned response predicted actual one-clock differential encoder motion on 29 physically executed control pairs at four distinct TT545 held roots. RMS error was 2.55 mrad versus 3.14 mrad for predicting zero. It got the sign right on 32 of 38 material joint effects. Screening 22 archived TT521 contacts produced at least three qualifying pre-contact commands on 16, including five short faults, one long and ten paid controls. The weak-long comparators were admitted explicitly in the physical plan, not counted as strong preflight examples. The tests below exclude the TT545 fitting releases.

| Archived physical receive | Width | Earlier outcome | One-clock lead | Actual following TT503 legal return, zero → lead |
|---|---|---|---|---|
| 9475 / 3 | Compact | Short fault | Fault | No next opportunity |
| 7754 / 2 | Compact | Short fault | Fault | No next opportunity |
| 4138 / 8 | Lateral | Short fault | Fault | No next opportunity |
| 8675 / 7 | Lateral | Short fault | Fault | No next opportunity |
| 15571 / 4 | Compact | Long fault | Fault | No next opportunity |
| 4474 / 4 | Lateral | Long fault | Fault | No next opportunity |
| 5578 / 6 | Compact | Legal, answered | Legal, answered | No → yes, different actual far return |
| 3425 / 2 | Lateral | Legal, answered | Legal, answered | No → yes, different actual far return |

Each pair physically received the same focal incoming ball and touched it in both roles. The actual zero branches reproduced archived actions, sensed data, placements, and scoring events. Every comparison contains 8–11 normalized joint commands changed by more than .025 on at least one axis. At the first actual command divergence, 7754 and 3425 met the registered next-encoder-direction/magnitude check, with 2.29 and 2.32 mrad attained. On 55–90% of eligible clocks by case, the modeled feasible correction gave less than 40% of the requested advance. The two retained controls yielded legitimate further arm returns after genuinely different far hits created by the changed move. They are not evidence that the learner fixed an identical missed second ball. The next own legal return ends the measured suffix, so its later far answer is not measured or used for legal credit.

Overall the two paid controls and physical-authority gate passed, but prior-fault rescue was 0/4 short and 0/2 long. No faults admitted a following return. The eight whole matched prefixes plus measured suffixes cost 56.9 process CPU seconds. No new release, follow-on model fitting, or dose sweep.

## Comparison to actually successful movement changes

This descriptive comparison uses native contact and racket separation in saved physical tapes. It compares the six failed TT567 interventions with eleven answered TT559 half-mentor repairs against their own prior unchanged TT553. TT559 conditions on success, uses different receipts and a different baseline, and therefore is not a causal comparison of methods. Both contact and first racket separation were present on both sides of all 17 pairs.

| Median absolute within-pair change | TT567 still-failed receipts (6) | TT559 answered repairs (11) |
|---|---:|---:|
| Departure speed | 0.16 m/s | 0.95 m/s |
| Departure velocity vector | 0.50 m/s | 1.52 m/s |
| Departure direction | 5.9° | 15.4° |
| First contact time | 1.0 ms | 6.3 ms |
| World impact point | 6.0 mm | 26.7 mm |
| Impact offset relative to racket origin, in world axes | 14.3 mm | 24.8 mm |

Larger motion is not automatically useful. TT567 on 9475 rotated actual departure by 36.8°, mainly taking 2.47 m/s out of the upward component, and still lost. In the TT559 repairs the median forward/upward velocity change was +0.74/+0.63 m/s, but five slowed in the forward direction and some made earlier or later contact. The useful next investment is preserving and teaching the materially different movements already found by actual coaching.

## Reproduce

Run from the repository root with the project Python, `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one BLAS/OMP thread. Input protocol paths and archived hashes are pinned.

```sh
python -m scripts.experimental.tt567_delay_inverse
python -m scripts.experimental.tt567_physical_servo play --core 0
python -m scripts.experimental.tt567_departure_comparison
python -m pytest -q tests/test_tt567_delay_inverse.py
```

The runner resumes existing signed tapes when the protocol matches. `departure-comparison.json` preserves the source pins, endpoint provenance, and all individual measurements for the archive-only comparison.
