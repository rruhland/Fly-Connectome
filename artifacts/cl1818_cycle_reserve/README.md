# CL1818 · Can a slower phase correction keep the paddle moving smoothly?

[Training protocol](PROTOCOL.md) · [Responsive camera roster](PLAY.md) · [Phase-only follow-up](GOVERNOR.md) · [Results](diagnostics.json) · [Checksums](files.sha256)

**Keep the current player.** On 224 archived simulations a bound on phase advance preserved every drop’s powered score while cutting rapid pitch turns from 327 to 81 in commands and 202 to 118 in measured motion. Most of the changed commands came too late to affect a successful lift. The paddle still hit rate or acceleration limits on 84% of pitch commands after the switch.

## Motor

The [CL1812 average motor](../cl1812_bounce_discovery/README.md) combines a table-trained estimate of arm response, automatic Ready, live encoder updates and a phase computed from optical return time and incoming velocity. Its average impulse at bounce frequency was estimated from earlier bounce practice. It frequently reversed rapidly when the apparent return shortened below eight reads. [CL1817](../cl1817_motion_reserve/README.md) found that although the pitch joints retained position range, most writes on the final successful cycles already reached rate or acceleration limits.

The [new readout](../../scripts/continual/cycle_reserve_motor.py) runs at 30 Hz. It preserves the CL1812 activation condition, optical interval estimate, movement caps, brake, stop and pan and roll controls. Bound the **total** phase increment after optical correction to 1/12 through 1/8 turn per read. This prevents the modeled half-cycle from lasting under four reads. Quantization, joint lag and oscillation can still cause rapid turns. The [governor-only version](../../scripts/continual/cycle_reserve_govern.cjs) uses all CL1812 average weights unchanged.

The second [motor](../../scripts/continual/cycle_reserve_play.cjs) also adds a signed correction to the requested rate of each pitch joint. Project shaft displacement by multiplying the current sideways velocity by the remaining nonnegative forecast lead plus one estimated interval. Add current displacement and divide the negative of that sum by 60 mm. Limit to ±1 and move one third of the way to it per read, using a zero input on absent observations. A correction of this size changes the center of joint motion over several exchanges. At the fitted gain it adds at most 0.672 count per exchange before limits and rounding. No hidden physical labels, seed, replayed stroke, teacher or search enter a decision.

The [fit](fit.json) reused 80 previous bounce drops. Only 47 met the public switch condition. Starting at the CL1812 mean-response law, [offline search](../../scripts/continual/cycle_reserve_train.py) sampled 20 paired perturbations for each of 36 generations. Fit the fifteen rates and the new coefficient, constrained positive. Use CL1812's nominal and ±10 ms graded awards, 1.6 times its base movement cost and a further .25 times the fraction of pitch writes reaching rate or acceleration limits. All scores use consecutive contacts beginning at physical contact two. A power requires paddle speed above 50 mm/s, rise of at least 45 mm and contact before expiry. A high power requires 50 mm. Rises ignore the speed gate. The practice subset reached 106 powers against 83 ordinary. No backpropagation.

Zero, constant +.5 and reversed controls replace only the signed input to the low-pass filter. Frozen disables arm-response updates after Ready with the signed law. Optical feedback stays live. In particular, the inherited [CL956 adapter](../../scripts/continual/shaft_learning.py) adjusts sideways velocity by adding its current coefficient times shaft displacement. Archived optical histories store the pre-adapter view. The practice fit and fixed-film screen used that view. Responsive play used the delivered view, including this automatic correction. The first verification attempt caught the difference at tick 23 on 181801. The [corrected verifier](../../scripts/continual/cycle_reserve_verify.py) recomputes the coefficient before each read from the preceding public measurements, checks its lesson after the read, then independently reconstructs the input and commands. No trained weights or generated trajectories changed.

## Mechanical comparison

[Reissue](../../scripts/continual/cycle_reserve_screen.py) · [224 films](screen.json.gz)

Keep the recorded optical histories, stop, pan and roll after divergence, then apply each motor with its own measured pitch response and quantized encoders. This tests timing and mechanical changes on fixed images. Reproduced all ordinary and CL1812 average issued commands, measured pitch and nominal and shifted scores from the original screen. The floor sums each drop’s minimum over 13 initial timing shifts in ±10 ms, holding commands fixed. Rapid pitch turns count changes of direction within three reads of another turn on that joint, ignoring speeds at or below 3°/s. The two counts are issued and measured.

| Motor | Powers | Rises | High | Floor | Reached 1 / 2 / 3 / 4 / 5 | Rapid turns |
|---|---:|---:|---:|---:|---|---:|
| Ordinary | 286 | 321 | 263 | 257 | 197 / 78 / 11 / 0 / 0 | 142 / 130 |
| CL1812 average | 298 | 342 | 275 | 258 | 197 / 70 / 22 / 8 / 1 | 327 / 202 |
| Phase bound alone | 298 | 341 | 275 | 258 | 197 / 70 / 22 / 8 / 1 | 81 / 118 |
| Signed | 296 | 341 | 273 | 257 | 197 / 69 / 21 / 8 / 1 | 80 / 109 |
| Zero | 296 | 342 | 273 | 259 | 197 / 70 / 21 / 7 / 1 | 82 / 108 |
| Constant | 298 | 342 | 275 | 253 | 197 / 70 / 21 / 8 / 2 | 82 / 107 |
| Reversed | 301 | 343 | 278 | 260 | 197 / 74 / 21 / 7 / 2 | 84 / 111 |
| Signed, frozen arm | 295 | 335 | 276 | 252 | 196 / 68 / 22 / 8 / 1 | 66 / 112 |

The signed motor gained 22 powers against ordinary and displaced twelve. Removing the best gain leaves +8. It preserved all openings, gained two previously absent pairs and lost eleven prior pairs. On the oldest 160 offers it gained only two powers net and lowered the timing floor from 171 to 165. The phase bound alone gained 23 and lost eleven vs ordinary. Neither motor reached six in this comparison.

**When the phase bound matters.** It changed 53 command tapes against CL1812 average. On only eleven did the first difference precede another successful lift. On 25 it occurred after the final power and before any recorded failure, and on 17 after a failed contact. From the switch, rapid issued turns fell from 253 to seven and measured turns from 130 to 46. Of the issued reduction, 141 turns were removed after failed contacts. The evaluator identifies failures after play. There is no failure signal from the physics engine in the player.

**Rate headroom did not improve with the bound alone.** Among 6,528 pitch writes on switched intervals, 2,090 reached a speed or acceleration limit for ordinary, 5,318 for CL1812 average, 5,462 for the phase bound and 5,111 for signed. Duration-weighted whole-arm measured jerk per speed was 488, 514, 507 and 505 s⁻² respectively, at 18.4, 18.6, 18.8 and 18.8°/s. Peak visible postexpiry travel in degrees was 3.89, 3.01, 3.01 and 3.05. The recording can end before 500 ms of postexpiry observation.

**Steering can help drift while costing lift.** Signed changed 90 tapes vs zero. At the first common powered contact strictly after the first changed write, absolute outgoing sideways speed averaged 113 vs 121 mm/s, smaller on 30 of 40 paired observations. Current radius increased on 33. Where both recorded another impact, radius was smaller on 16 of 20 and averaged 51.6 vs 52.9 mm. These are conditional comparisons. Signed gained two and displaced two powers overall. Against reversed, signed gained two and displaced seven. Five first losses cleared 70 mm but reached only 38–45 mm/s paddle speed vs 51–61 mm/s for reversed. The other two crossed beyond the rim. A feedback signal can change actual movement while missing the speed needed for the current return.

## Responsive camera comparison

[Trial code](../../scripts/continual/cycle_reserve_play.py) · [Primary grades](play.json.gz) · [Phase-only grades](governed.json.gz) · [Analysis](../../scripts/continual/cycle_reserve_analysis.py)

Each primary controller received its own rendered side and wrist exposures through its own expiry. There were sixteen independent first drops, fourteen on deliberately lively materials, plus four unlaunched holds on the signed controller. All were new draws within a familiar simulated family. No online experience is carried between drops. The fitted controllers used previous bouncing practice and table-informed calibration. Nothing here tests a new skill from table alone, qualification, physical hardware, or sustained operation beyond the two-second horizon.

[Phase bound alone](GOVERNOR.md) was added as a follow-up after seeing the archived results and while the main trial was running. Use identical CL1812 average weights and automatic Ready. [Reissue](../../scripts/continual/cycle_reserve_govern.py) against each average trace, including all commands through expiry and physical pitch. If even one issued value differs, run the alternative from the start with responsive cameras and verify matching observations through the first changed write. The follow-up reuses the same sixteen assignments and is exploratory.

![Power counts and rapid turns across the new drops](comparison.svg)

| Motor | Powers | Early / later | Rises | High | Floor | Reached 1 / 2 / 3 / 4 / 5 / 6 | Matched turns | Full turns |
|---|---:|---:|---:|---:|---:|---|---|---|
| Ordinary | 25 | 13 / 12 | 32 | 25 | 22 | 14 / 9 / 2 / 0 / 0 / 0 | 13 / 16 | 13 / 16 |
| CL1812 average | 31 | 20 / 11 | 36 | 31 | 25 | 14 / 9 / 6 / 2 / 0 / 0 | 23 / 21 | 34 / 33 |
| Phase bound alone | 31 | 20 / 11 | 35 | 31 | 25 | 14 / 9 / 6 / 2 / 0 / 0 | 5 / 9 | 5 / 12 |
| Signed | 29 | 20 / 9 | 37 | 29 | 25 | 14 / 8 / 5 / 2 / 0 / 0 | 5 / 7 | 5 / 9 |
| Zero | 28 | 19 / 9 | 36 | 28 | 25 | 14 / 8 / 5 / 1 / 0 / 0 | 5 / 7 | 5 / 11 |
| Constant | 29 | 20 / 9 | 37 | 29 | 25 | 14 / 8 / 5 / 2 / 0 / 0 | 5 / 7 | 5 / 10 |
| Reversed | 28 | 19 / 9 | 35 | 28 | 25 | 14 / 8 / 5 / 1 / 0 / 0 | 5 / 8 | 6 / 10 |
| Signed, frozen arm | 29 | 21 / 8 | 38 | 29 | 24 | 13 / 8 / 5 / 3 / 0 / 0 | 6 / 7 | 6 / 11 |

Matched windows run through the earliest stop across all eight tracks. Full includes each actor’s own active window. Early and later each contain eight independent starts. Two weaker surfaces in the later half gave three powers for every motor and never activated the signed branch. Four unlaunched holds stayed inactive.

**The phase bound kept every nominal power on the new starts.** Six of sixteen trajectories needed a fresh render. Four changed before a further successful contact. Compared with ordinary it gained seven powers and displaced one on 181812. Removing the largest gain leaves +3. Median stayed two. Rapid pitch reversals on the matched window fell to five issued and nine measured vs ordinary 13 and 16. Across each complete active window there were zero rapid issued pitch turns after switching vs 29 for CL1812 average. No offer reached five.

**The signed motor passed the narrow movement screen, with weaker evidence for transfer.** It gained seven powers and displaced three vs ordinary. Removing the largest gain leaves +1. All gains occurred in the first half and all losses in the second. Median fell to 1.5. Signed and constant gave identical scores on every start despite eleven different command tapes. Against zero and reverse, the sole extra power came on 181806. Against frozen it gained three and lost three. The comparison does not establish a score benefit from signed steering or online arm learning.

Signed changed twelve trajectories vs zero. Outgoing absolute sideways speed at the first shared powered lift after divergence was lower in six of six comparable cases, averaging 119 vs 127 mm/s. This advantage disappeared against constant, where each was smaller three times. The CL956 adapter changed the steering signal on seven of thirteen switched starts. Recomputing each issued step on the observed prefix without that adapter found a first difference only on 181802, at tick 27, by one shoulder count. This is a single-step sensitivity result without a changed camera history.

**Other movement measures still favor ordinary.** Matched measured arm speeds were 19.9, 19.9, 20.1 and 20.1°/s for ordinary, CL1812 average, phase bound and signed. Jerk per speed was 492, 556, 546 and 541 s⁻². The respective measured reversal counts across all axes were 247, 305, 302 and 302. On matched windows from the switch, 346, 742, 752 and 707 of 873 pitch writes hit a rate or acceleration cap. Peak visible postexpiry travel was 2.22° for all four, with complete 500 ms windows on 13, 11, 11 and 11 drops.

Two releases show the difference between sideways control and consistent lift. On 181809 the signed motor's second lift reached 69 mm at 42 mm/s paddle speed, followed by a stronger third contact. Its credited streak ended at one. The phase-only motor reached 71 mm at 51 mm/s and kept all three powers. Zero, reversed and constant also fell short on lift two. On 181810 the opening missed the speed gate in every condition. The signed motor reached 81 mm at 30 mm/s, then supplied four consecutive lifts with upward speed 126–198 mm/s and rise 76–91 mm before the ball escaped. Zero, reversed, constant and frozen also made four later lifts. The official grade stays zero in every case. See `after_failure` in the diagnostic file.

**Terminal check.** On 181808, CL1812 average issued five counts of roll on its last write. The [historical mechanical assertion](../../scripts/continual/pair_leverage.py) requires every axis to end within four counts. That trace fails the assertion. The [active camera brake](../../scripts/continual/camera_brake.cjs) applies that four-count limit to the three pitch joints. Their last increments were all four, and roll stayed within the general eight-count bound. The [audit](../../scripts/continual/cycle_reserve_audit.py) records the failure and checks every other original condition on the same commands. The fixed-film prefix comparison also encountered that roll when evaluating the phase alternative with the average trace's roll held fixed. No commands, grade, limits or stop changed.

## Decision

The [jerk diagnostic](JERK.md) localizes 79% of the extra measured jerk energy to movement shared by the three pitch joints.

Keep the phase bound for further testing in simulation. Fewer rapid turns can coexist with more total reversals and less available acceleration. Test whether learning to spread the pitch correction over the preceding arc can preserve upward speed on the current lift. Hold the phase bound fixed and compare signed, constant and disabled correction against replicated ordinary and CL1812 average. Check both command and measured movement over longer, explicitly expiring trials. Require recovery of earlier displaced wins and a gain away from the first few favorable offers before considering a change.

## Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with NumPy, SciPy, MuJoCo, OpenCV, Node, C++17 and pytest. Preserve prior artifacts and the three CL1818 protocol documents. Run the commands from the repository root in a separate copy without generated CL1818 outputs. Writers use exclusive creation. CPU readings in regenerated files change hashes. The phase-only follow-up ran concurrently on the same core. The verification process started on core 2 and moved to 0.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_reserve_train
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_reserve_screen
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_reserve_play 0 28
taskset -c 0 .venv/bin/python -m scripts.continual.cycle_reserve_audit verify
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_reserve_audit govern
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_reserve_analysis
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_reserve_chart
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_cycle_reserve_motor.py
sha256sum --check artifacts/cl1818_cycle_reserve/files.sha256
```

The [tests](../../tests/test_cycle_reserve_motor.py) check causality, guards, actuator limits, controls, calibration, strict end failures, the alternative velocity signal and scores. The [SVG](comparison.svg) is generated from the checked aggregate file. Use the digest manifest on the delivered files before regeneration. The implicit timing of verification and whether phase-only cases were generated previously can change cost and provenance fields.

Thirteen tests passed. Main CPU seconds were 56.45 for fitting, 20.93 for the film screen, 646.40 for the seven primary camera roles and holds, 205.12 for their verification, 82.48 for the phase-only study including earlier generation and 2.88 for diagnostics. Total 1,014.26 seconds from the unrounded values. This excludes repeats of interrupted verification during investigation of the input adapter and final roll assertion, inspection, plotting and tests. Interrupted checks alone included more than 100 additional CPU seconds. Total usage was not observable.
