# CL2115 · When the moving grip can sustain the ball

**A simulated grip mode can store enough energy to matter. Its strength on the real arm remains unknown.** At the same desk frequency, damping, arm, signed limits and 200 g effective impact mass, changing how much of the blade motion participates in the mode gave the unchanged camera player five powered triples instead of zero. Freezing both updates gave six. An offline search found four sequences of eight on that alternative at +160 mm, all under two of the eight desk interpretations. They required a longer diagnostic window than the player had. Keep the player, movement limits, grip and release unchanged.

## Why the third return failed

On [CL2111](../cl2111_reversal/README.md) at +160 mm, all 48 attempts that made second contact earned an opening. Of 34 reaching a third contact, 13 earned a pair. Among the other 21, only one failed the upward speed test, but **all 21** fell short of simultaneous rise and clearance. Twelve rose enough in world coordinates. Of the 13 pairs, 11 still reached a fourth contact. There the median normal speed of the local blade was only 31 mm/s, eight below or equal to 50 mm/s. All 11 rose less than 45 mm. Median simultaneous clearance was 29 mm. Chasing the ball horizontally at this point cannot by itself restore that lost lift.

Use all eight releases in each of eight [CL2048](../cl2048_desk_fit/README.md) interpretations. The first four have constant restitution and the other four vary with speed. They share underlying recordings and are development cases. Credit starts on physical contact two. Require upward local blade speed above 50 mm/s and 45 mm of both rise and clearance at the same dense instant on every return. Every missed start counts zero. All movement is simulated. The shifted release puts the ball 160 mm above the earlier starting position. This study provides no assurance about human clearance, sensor availability, grip, motor safety or real performance.

## Existing public player

The [unchanged CL2111 player](../../scripts/continual/reversal111_panel.py) uses the prior learned rates, visual upturn, public camera observations, encoder readings and command acknowledgements. Replayed the exact histories independently after regenerating both projected cameras on changed trajectories. Each interpretation starts with empty experience and carries it through eight offers. Fixed freezes both updates. The same 60 reads, visual start and expiry rules remain. Numbers are openings / pairs / triples / fourths over 64 offers with no eights.

| Simulated response | Updating | Fixed | Updating pairs gained / displaced against fixed |
|---|---:|---:|---:|
| Rigid | 48 / 15 / 2 / 0 | 47 / 19 / 2 / 0 | 1 / 5 |
| Desk .33 | 48 / 13 / 0 / 0 | 48 / 13 / 0 / 0 | 1 / 1 |
| Mild external | 47 / 9 / 3 / 0 | 46 / 10 / 4 / 0 | 1 / 2 |
| Strong external | 48 / 28 / 7 / 1 | 46 / 25 / 4 / 2 | 3 / 0 |
| Desk .33 with angular reaction | 48 / 13 / 0 / 0 | 48 / 12 / 0 / 0 | 1 / 0 |
| Desk .93 with angular reaction | 48 / 18 / 5 / 0 | 46 / 19 / 6 / 0 | 0 / 1 |

The two loaded desk cases received the same 64 activation ticks. Both earned two first-drop openings and pairs across eight histories. The higher participation earned one first-drop triple in either role. At 50 mm its updating player earned 46 / 17 / 5 against fixed 46 / 19 / 5. Against loaded .33 the higher participation gained seven pairs and displaced two. Measured RMS joint speed rose from .179 to .201 rad/s, jerk per speed changed from 617 to 616/s², rapid reversals from 4.53 to 5.73/s and 500 ms held encoder travel from 8.10 to 14.12 counts. The weak contribution from updating and added movement preclude a learning or smoothness claim.

[Projected plan](PUBLIC.md) · [Reissue scores](public.json) · [Loaded .33](loaded-000.json.gz) · [Loaded .93](loaded-001.json.gz)

## Can motion build up from rest?

The [privileged search](../../scripts/continual/grip_cycle115.cpp) starts after a passive collision from stationary preparation. It keeps the CL2111 start, 30 Hz commands, ±34 counts, ±8 step and ≤4 change in step including braking, preserving pan and roll. The CL2087 clock propagates full position, velocity, tilt, spin, disk, sliding and flight. No moving initialization, ball reset or correction of the contact position. From one impact to the next, generate 1,536 candidate paths of independent pitch rates near a shared rhythm, clipped for remaining travel and braking. Keep up to 32 by departure energy, longitudinal alignment and accumulated clearance. Stop branching at impact nine, brake and hold. Exact known states, future simulation and long runs exist **only** in this diagnostic. A selected tape proves feasibility in a particular simulation. Misses are inconclusive, and the search can miss returns already achieved by the player.

[Initial plan](PROTOCOL.md) · [After two pilots](SCREEN.md) · [Dense replay](replay.json.gz) · [Scores](summary.json)

| Response without additional reaction | Through 1 / 2 / 3 / 4 / 8 by 120 reads | Triples by prior expiry | Eights by last changed target | Eights with 5 ms extra delay | Eights adding reaction |
|---|---:|---:|---:|---:|---:|
| Rigid | 50 / 31 / 13 / 4 / 0 | 13 | 0 | 0 | 0 |
| Desk .33 | 50 / 19 / 3 / 0 / 0 | 3 | 0 | 0 | 0 |
| Mild external | 49 / 11 / 4 / 4 / 4 | 4 | 3 | 3 | 0 |
| Strong external | 49 / 33 / 29 / 28 / 28 | 28 | 5 | 11 | 1 |

None reached eight by 60 reads. By 120, all 28 strong eights also cleared 50 mm. Only two survived a one-read shift, zero with reaction and extra 5 ms combined. Median subsequent center travel during 500 ms of unchanged targets was 94 mm for those 28, maximum 157 mm. The solver can finish braking before the last qualifying rise or hit. Count all subsequent physical returns separately from the prefix at the last target change. Prior-expiry scores merely censor the long trajectory at an old time. They do not certify that a new camera history would allow it to continue.

### What changed in the physics?

Use [CL2084](../cl2084_blade_clock/README.md)'s damped mode driven by the vertical motion implied by the joints. The blade tilts around a 220 mm lever. The assumed share multiplies the mode's relative displacement and the gripper camera follows the same rotation. The desk interpretation has damped frequency 3.12 Hz and decay 4.826/s with assumed .33 participation. The mild and strong external hypotheses are 3.0 Hz, 1.894/s, .67 and 3.8 Hz, 1.675/s, .93. They draw on a [different SO-101](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L307-L343). These shares are hypothetical. At the original frequency and decay the linear ratio of center motion to drive at the damped frequency is about 1.27 at .33 and 2.23 at .93. Energy comes from the moving arm. The model prescribes encoder response without motor loading from the blade.

The [additional reaction](../../scripts/continual/grip_cycle115_score.py) keeps each instantaneous ball impulse from the previous contact law. Extend [CL1901](../cl1901_blade_reaction/README.md) to an angular displacement. At longitudinal offset y and relative angle θ the normal displacement per unit of center flex is J = (1 + y/.220)/cos θ. A ball of mass 2.7 g with apparent restitution e at closing speed c imparts an opposite center velocity increment −.0135 J (1 + e)c for 200 g center effective mass. Divide by participation when applying to the internal speed. The implied instantaneous normal material restitution is e + .0135 J² (1 + e), capped at one by reducing the kick if necessary. This adds a delayed recoil, without applying another loss to the departing ball. Neither this mass nor a fixed physical material law is established. Tangential recoil, feedback torque on the arm, asymmetric flex, air drag, and irregular bus timing remain outside the test.

### Retune the search with recoil already present

The [response study](RESPONSE.md) crossed frequency, decay and share on 16 favorable cases (interpretations 0 and 4, including the pilots). Rows show **eights including residual motion**. The identical reference is then shifted by 5 ms in the acknowledgement clock.

| Frequency | Decay | .33 nominal / delayed | .93 nominal / delayed |
|---|---:|---:|---:|
| 3.12 Hz | 4.826/s | 0 / 0 | 3 / 3 |
| 3.12 Hz | 1.675/s | 0 / 0 | 4 / 1 |
| 3.8 Hz | 4.826/s | 0 / 0 | 9 / 7 |
| 3.8 Hz | 1.675/s | 1 / 1 | 12 / 4 |

On the full 64 with the loaded camera player providing activation and seed motion, .33 at desk timing gave 50 / 15 / 3 / 0 / 0 vs .93 at **the same frequency and decay** with 50 / 18 / 10 / 4 / 4. All four eights reached eight by the last changed target, then nine with residual motion. All survived 5 ms more delay at 50 mm in the full window. Original expiry gave only three fourths, no eights. The four long cases were offers 0, 1 and 3 in interpretation 0 and offer 3 in interpretation 2. Both interpretations have constant restitution. Success was concentrated in the longer initial arcs that the arm could follow into its natural period. Across those examples, the intervals after the first powered strike through the eighth ranged from 313 to 347 ms. Flex peaked at 4.25–4.43°, measured joint speed at 31.1–31.6°/s. Subsequent held center travel was 31–53 mm.

[Response results](response.json.gz) · [Loaded camera protocol](OPTICS.md) · [Search implementation](../../scripts/continual/grip_cycle115_response.py)

## What remained after a stop?

[Recovery search](../../scripts/continual/grip_cycle115_brake.py) · [29 paired examples](brake.json.gz)

Use the 29 loaded eights across the eight response combinations on 16 selected releases. Branch only after both the eighth credit and cessation of reference movement. At that point a separate offline search used up to 12 more reads of bounded motion to oppose the oscillation. Compare against holding from the identical branch. Score both through the same final read, 400 ms plus a further 500 ms later.

* Median absolute vertical center travel including the extra active movement fell from 58.5 to 30.9 mm. All 29 decreased. Median travel on the final shared 500 ms was 17.3 vs 2.1 mm, at least halved on 24/29. On the first 500 ms following each branch's own last target change it was 49.6 vs 2.5 mm, halved on all 29.
* Maximum joint speed stayed at 31.6°/s. Median measured jerk per speed rose from 608 to 614/s², with rapid turns rising from 9.41 to 9.81/s. Median issued jerk per speed rose from 640 to 667/s² and rapid turns from 12.69 to 14.56/s. These are CL1956 measures at 30 Hz across the paired full records including waiting and hold. The extended action reduced final streaks in 21/29, from median nine to eight. Reducing residual motion trades off with sustained contact.
* This teacher knew the full state and could keep issuing motion. It illustrates a possible training target for physical recovery while still active. An independent stop must always take precedence. This is neither an emergency stop procedure nor evidence that the arm would have settled.

## What does the real record support?

[Optical analysis](optics.json) · [Measured motion comparison](../../scripts/continual/grip_cycle115_optics.py)

Replay the existing public Desk 65 derived data by [CL2084](../cl2084_blade_clock/README.md)'s method, substituting recorded pitch for any servo simulation. Compare ball motion relative to the detected blade, with the same 4,099 alternatives for contact, spin, angle, camera timing and scale. Select each model on 51–54 only and freeze for 55–58. The earlier rigid and .33 unloaded fits reproduced exactly. The cost combines clipped mean position error in apparent radii with the two low-time discrepancies scaled by 40 ms. A lower value is better.

| Model | Fit ID | Early cost | Later cost | Later matches | Later cost at original #553 |
|---|---:|---:|---:|---:|---:|
| Rigid | 3524 | .854 | .858 | 3 | 1.252 |
| Unloaded desk .33 | 2873 | .823 | .998 | 3 | 1.152 |
| Loaded desk .33 | 2873 | .810 | .998 | 3 | 1.155 |
| Loaded desk .93 | 3110 | .868 | 1.579 | 1 | 1.060 |
| Loaded strong | 1576 | .794 | 1.271 | 2 | 1.011 |

The high-participation fit lost two later matches against the loaded standard. Holding the nuisance parameters at the original #553 reverses the cost ranking, with three later matches on each. Neither comparison supports assuming the stronger response. Interpretation #553 itself yielded no powered pair for either loaded desk player or its teacher. Absolute blade positions are missing from these public records.

### A measurement that could separate the responses

[Measurement plan](MARKS.md) · [Reader](../../scripts/continual/grip_cycle115_marks.py) · [Projected results](marks.json) · [Camera challenge](IMAGES.md)

From the first 650 ms after activation use only measured pitch, timestamps, stationary side reference and delivered side blade-center observations. Convert apparent lift using the nominal 76 mm radius. Convolve the [CL2067](../cl2067_ready_flex/README.md) local pitch tangent with each candidate mode over five shutter samples across 26 ms. Do not use ball impacts or their contribution to recoil. Minimize mean absolute apparent error over ages 15–80 ms and scales .80–1.20. Require eight marks, 5 mm of estimated arm motion, ≤2 mm error and .5 mm separation. The camera attached to the moving gripper alone lacks this fixed side reference.

The two-way comparison separated 127/128 projected loaded movements, with zero wrong answers. Adding rigid, mild and strong candidates gave 40/64 correct on .33 and 27/64 on .93. The other 61 were unresolved, no wrong answers. On just the first drop in each history it gave 15/16 correct. With extra ±6 ms timestamp jitter and .65 mm Gaussian elevation noise, five-way coverage fell to 47/128. These are repeated historical releases, simulated pixels and a finite library.

[Rendered test and false calls](images.json) · [High-participation image histories](mjpg-high.json.gz)

On 192 projected responses outside the binary pair, the two-way rule confidently misidentified **all 64 rigid and all 64 mild** cases. It abstained on all 64 strong cases. Reject binary identification. The wider library accepted 44 rigid, 61 mild and 64 strong correctly without a wrong call. It also identified all 32 CL2111 rendered desk movements but only three of 16 rendered high-participation movements, abstaining on the other 13. An accurate nearest choice in this small library does not establish the actual response.

The 16 new high-participation attempts use two previously screened interpretations (0 and 4), both with coupled wrist and side MJPG. CL2111 updating earned 16 / 11 / 5, fixed 15 / 12 / 4. At 50 mm, 15 / 11 / 5 vs 15 / 11 / 3. One pair displaced, one third gained. Neither earned a fourth. The earlier rendered comparison on those interpretations earned 16 / 8 / 0. It also lacked the angular reaction so this comparison alone cannot attribute the difference to participation.

## Does this help at the original height?

[Ordinary height](ORDINARY.md) · [Results](ordinary.json.gz)

On all 64 original starts including one wait, the loaded offline teacher reached 35 / 3 / 0 with .33 at desk timing and 19 / 3 / 0 at .93. The lower-damping 3.8 Hz external alternative reached 16 / 6 / 5 / 4 / 3 through eight under the extended horizon. It retained one eight with 5 ms more delay and had no eight by the earlier visual expiry. This uses the original start times, with no new image confirmation. The 3.12 Hz result depended on having a longer first flight. A different initial trajectory, lateral drift and solver limitations could also affect it.

**Decision.** Keep the coupled loaded variants as distinct practice conditions. Seek public side-view evidence of how blade motion changes after the last strong drive and whether the face is still moving after the encoders settle. Compare at matched exposure age and with body and tilt uncertainty. Test learned active damping with unchanged expiry and stop semantics. Avoid tuning to resonance or assuming that stronger compliance is desirable. No new deployment, hardware recommendation, qualification, device access or settings change.

## Reproduction

[Independent recount](../../scripts/continual/grip_cycle115_report.py) · [Report](report.json) · [Tests](../../tests/test_grip_cycle115.py) · [Checksums](files.sha256) · [Decision](decision.csv)

Use the CL1725 Linux environment and pinned public Git history from the repository root. The recount needs only Python. It verified 177 input paths. The simulated public comparisons reissued 48,000 decisions, including the original nominal projected control. Ten tests passed, including independent stationary angular response and impact grading, measured deadline restrictions, braking limits, causality and replayed results.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum --check artifacts/cl2115_grip_cycle/files.sha256
taskset -c 3 .venv/bin/python -m scripts.continual.grip_cycle115_report
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_grip_cycle115.py
```

To reproduce in a separate checkout keep plans and earlier studies, with all generated CL2115 JSON and compressed JSON absent. Run the commands in order. CPU times and dependent hashes may vary.

```sh
for part in '' _score _public _response _brake _optics _loaded _compare _images _ordinary _report
do
    taskset -c 3 .venv/bin/python -m "scripts.continual.grip_cycle115${part}" || exit 1
done
```

Production counters total 430.41 parent CPU seconds. The pilot used 3.18 s. Both exclude compiler, initialization and test overhead. During development a speed calculation used the wrong difference axis, and an in-memory public check needed the same tuple-to-list conversion as saved logs. The braking helper had assumed float input. Repeating after accepting integer inputs gave identical rows. The initial braking run used another 13.70 s. Failed runs and minor diagnostics are outside the production counter.
