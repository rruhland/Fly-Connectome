# CL1827 · Can the arm keep its rhythm with less jerk?

[Protocol](PROTOCOL.md) · [Fresh roster](PLAY.md) · [Diagnostics](diagnostics.json) · [Checksums](files.sha256)

**The motor reduced jerk on eight of eight switched starts.** Shared smoothing kept 30 powers against 29 for phase-only on twelve fresh camera drops. Its extra measured rapid turns and slower pitch cycles leave the current player in place.

## Method

On [CL1818](../cl1818_cycle_reserve/JERK.md), movement shared by shoulder, elbow and wrist accounted for 79% of the additional measured squared jerk under the phase governor. The [new motor](../../scripts/continual/pitch_slew.py) keeps the CL1812 mean response, camera, 30 Hz clock, encoder feedback, limits, brake and stop. It uses the CL1818 phase-only motor as its primary reference. With the ordinary player still active, the switch requires a revised public forecast, an estimated ratio above .71, passage of the original forecast and an estimated period of at least eight reads. The governor advances by 1/12 to 1/8 turn per read. No stroke lookup, hidden labels, backpropagation or per-read search.

Let v and p be the last two **issued** pitch increments in encoder counts. Start at the desired rate including ordinary position and velocity feedback. Clip it to ±8 and within four counts of v to get d. The change in acceleration implied by that request is d − 2v + p. Subtract a fraction of its mean across the three joints from each d. The independent control subtracts a fraction of each joint's own change. The standard rounding, rate, range, acceleration and age limits still apply. Ramp both the gain and a readout shift linearly over the first estimated period. A negative shift delays the readout without changing the phase state. Zero gain bypasses the new operation.

A **power** requires upward paddle speed above 50 mm/s and rise of at least 45 mm before expiry, counted consecutively from physical contact two. High uses 50 mm rise. Rises omit the speed gate. The floor sums each offer's worst powered score across thirteen initial timing shifts within ±10 ms while replaying fixed commands. The grade stays at the first failure even if later contacts recover. All experiments are development in a familiar simulated family with prior bounce practice. No hardware, sealed sets, live changes or qualification.

## Reused histories

The [grid fit](fit.json) scored 91 settings on 16 earlier CL1818 phase-only runs, reissuing pitch and updating the body with the original optical history, pan, roll and stop held fixed. Six of 42 shared and seven of 42 independent candidates passed the training limits. Shared chose .20 gain and −.25 read shift. Independent chose .125 and −.50. Both kept totals at 31 powers and 31 high, raised the floor from 25 to 26 and reduced measured jerk per speed from 549.1 to 532.2 and 530.2 s⁻² respectively. Shared kept all individual scores but raised rapid turns from 5 issued and 12 measured to 7 and 15. Independent displaced one power for another.

The [224-film screen](screen.json.gz) exactly recovered the archived ordinary and phase commands and shifted scores with measured pitch within 10⁻⁹°. Each pair in the last two columns gives issued then measured. A rapid pitch turn is a reversal on the same joint within three reads of another, ignoring speeds at or below 3°/s. Whole-arm jerk per speed is the duration-weighted mean of each active trajectory's RMS jerk divided by RMS speed.

| Motor | Powers | Rises | High | Floor | Rapid | Jerk / speed (s⁻²) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 286 | 321 | 263 | 257 | 142 / 130 | 547 / 488 |
| Phase only | 298 | 341 | 275 | 258 | 81 / 118 | 573 / 507 |
| Shared | 297 | 335 | 274 | 258 | 92 / 111 | 558 / 497 |
| Independent | 296 | 335 | 273 | 256 | 82 / 122 | 559 / 496 |
| Independent at shared settings | 295 | 332 | 272 | 257 | 92 / 115 | 558 / 496 |
| Shift only | 299 | 342 | 276 | 257 | 85 / 108 | 570 / 504 |
| Shared with arm updates frozen | 293 | 330 | 274 | 248 | 75 / 120 | 558 / 498 |

Shared gained six powers against phase, displaced seven and kept every opening. Its net changes were −2 on 40 CL1770 offers, +1 on 24 CL1787 and zero on 160 CL1755. Issued and measured speeds changed from 25.20 and 18.79°/s to 25.21 and 18.92°/s. The equal-parameter independent control achieved similar jerk reduction. These simulations keep old observations after the commands diverge.

## Fresh responsive cameras

[Simulation](../../scripts/continual/pitch_slew_play.py) · [JavaScript motor](../../scripts/continual/pitch_slew_play.cjs) · [Reissue checks](../../scripts/continual/pitch_slew_verify.py) · [Paired scores](play.json.gz)

Twelve new first drops used six separately rendered camera trajectories apiece. Each motor saw its own images and stopped independently within two seconds. Assignment was paired across roles. Shift alone uses −.25 read. Frozen retains shared smoothing and live optics with joint response updates disabled after Ready. No across-offer learning. Four more holds used shared without a launch. The verifier reconstructs every pitch request from the public prefix in Python, reissues the commands with an independently compiled C++ loop, checks the issued tapes and measured pitch and compares observations through the first differing write. The temporary compilation uses two free coefficient fields. Historical sources stay unchanged.

![Measured movement and powers on three fresh starts](pitch.svg)

| Motor | Powers | First / last six | Rises | High | Floor | Reached 1 / 2 / 3 / 4 / 5 / 6 |
|---|---:|---:|---:|---:|---:|---|
| Ordinary | 23 | 14 / 9 | 25 | 23 | 18 | 10 / 9 / 4 / 0 / 0 / 0 |
| Phase only | 29 | 21 / 8 | 30 | 29 | 19 | 10 / 8 / 5 / 3 / 2 / 1 |
| Shared | 30 | 22 / 8 | 31 | 30 | 20 | 10 / 8 / 5 / 4 / 2 / 1 |
| Independent | 29 | 20 / 9 | 30 | 28 | 19 | 10 / 9 / 5 / 3 / 1 / 1 |
| Shift only | 28 | 20 / 8 | 29 | 28 | 19 | 10 / 8 / 5 / 2 / 2 / 1 |
| Shared with arm updates frozen | 33 | 24 / 9 | 34 | 33 | 23 | 10 / 9 / 5 / 4 / 3 / 2 |

The median stayed two for every motor. Eight offers switched and all eight shared command tapes diverged from phase. Six had another credited lift in common after divergence. Shared increased paddle speed on all six, averaging 162 vs 133 mm/s, and rise from 100 to 107 mm. Absolute outgoing sideways speed improved on three and worsened on three, averaging 108 vs 101 mm/s. The two offers that changed score against phase explain the net gain. Removing the better one leaves −1.

* **182701 lost one.** Shared raised the second lift from 99 to 109 mm. Absolute sideways speed rose from 48 to 80 mm/s. By lift four, radius increased from 29 to 43 mm. The fifth missed the face at 81 mm.
* **182706 gained two.** Shared raised the second lift from 107 to 117 mm while reducing sideways speed from 71 to 46 mm/s. On lift three it further reduced sideways speed from 78 to 18 mm/s. Phase scored three and shared five, with four to six over timing shifts. Frozen reached six at nominal timing.
* **182704 tied at six.** Shared still drove lift six upward at 156 mm/s with 65 mm rise 1.94 seconds into the two-second window. Outgoing lateral speed reached 218 mm/s. Three of thirteen timing shifts scored zero. This run shows six powered contacts and gives no evidence of stable indefinite continuation.

Neither weaker surface engaged the motor. The common failure on 182705 came after an early edge stop. The other zero on 182711 had paddle speed 46 mm/s and 42 mm rise on the opening. Frozen already issued different commands on every offer before phase engagement. Its three-point advantage here and two lost openings on the fixed screen give no reliable evidence that continued arm updates improve scores.

## Movement

Matched movement includes the first stopped read at the earliest stop across all roles. Full movement uses each role's own active window. Pairs within cells give issued / measured, except the last column. Cycle rate is measured after the common switch boundary. From the mean pitch velocity, ignore samples at or below 3°/s in magnitude. Take nonoverlapping intervals between successive reversals of the same sign and divide the completed cycles by their pooled seconds. Incomplete cycles drop out, so this estimate depends on which cycles finish.

| Motor | Matched speed (°/s) | Matched jerk / speed (s⁻²) | Matched rapid | Full jerk / speed (s⁻²) | Full rapid | Matched measured Hz (cycles) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 23.13 / 19.13 | 568 / 500 | 11 / 14 | 564 / 499 | 11 / 14 | 2.84 (7) |
| Phase only | 25.13 / 19.75 | 627 / 545 | 4 / 3 | 632 / 549 | 4 / 3 | 3.41 (14) |
| Shared | 25.23 / 20.01 | 600 / 525 | 3 / 5 | 603 / 530 | 3 / 6 | 3.21 (12) |
| Independent | 25.25 / 20.13 | 593 / 520 | 3 / 5 | 604 / 522 | 3 / 6 | 3.21 (12) |
| Shift only | 25.34 / 20.05 | 628 / 540 | 3 / 3 | 631 / 541 | 3 / 4 | 3.30 (12) |
| Shared with arm updates frozen | 24.93 / 19.90 | 586 / 521 | 5 / 5 | 592 / 528 | 5 / 6 | 3.24 (12) |

**Shared reduced both raw jerk and jerk per speed on all eight switched starts**, issued and measured, over matched windows. The four unswitched offers tied. Measured RMS jerk averaged 10,731°/s³ for phase and 10,485 for shared. The common pitch component explained 85% of the decrease in summed squared third differences, 2.43 of 2.86 deg². From the switch, shared reached a rate or acceleration limit on 438 of 606 matched pitch writes, down from 504 for phase but still above ordinary's 188. Matched measured reversals across all five axes fell from 229 to 221, against 189 for ordinary.

**The arm also cycled more slowly.** Across full windows phase and shared each completed 18 observed cycles at 3.46 and 3.27 Hz. In a [post hoc comparison](cycles.json), pair the same numbered complete cycles within each matched offer. Six of twelve pairs across five starts had the same duration in reads. Their mean speed rose from 19.32 to 19.63°/s. Five had lower measured jerk per speed, averaging 532 vs 503 s⁻² for phase and shared. Only three had lower raw jerk. This small subset cannot establish an effect at fixed cadence.

**The rapid-turn condition failed.** The extra matched turns occurred at wrist read 37 and elbow read 38 on 182704, before the fourth power. Both independent and frozen controls also added two rapid turns on that offer. On full windows shared added a further elbow reversal on 182702 after its final power. Peak visible postexpiry travel was 2.21° for ordinary, phase and shared with complete 500 ms tails in seven, six and six trials. The stricter historical terminal assertion recorded no failure. All four unlaunched holds stayed inactive.

## Decision and next test

**Keep the current player.** Shared gained eight powers and lost one against ordinary, but exceeded ordinary's jerk and reduced cadence relative to phase. Shared gained one net power over phase, all in the first six offers. It also beat independent by one overall. It failed the rapid-turn condition and the independent motor reached lower jerk. There is no distinct advantage for coupling the three joints, or for online updates over frozen on these starts.

A follow-up could attenuate the feedback continuously when a joint's last two measured turns approach the three-read threshold, using only encoder motion. Compare that change to constant gain, independent feedback and phase-only on fresh assignments. Match measured cycle period and speed, require no new rapid turns before the last power and preserve timing floors. Track the 182701 edge loss separately from the 182706 gain. Evaluate any promising motor on longer trials before claiming sustained play.

## Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with NumPy, SciPy, MuJoCo, OpenCV, Node, C++17 and pytest. Run from the repository root. Verify the delivered manifest and tests before regeneration. For regeneration in a separate copy keep prior artifacts plus the two protocol files and start without other CL1827 outputs. Writers create files exclusively. The fit includes CPU time, so its regenerated hash will differ from the original in PLAY.md. Preserve that file as the original record. The verifier may run concurrently with camera generation as it did here.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum --check artifacts/cl1827_pitch_slew/files.sha256
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_pitch_slew.py

taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_fit
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_screen
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_play 0 28
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_verify
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_analysis
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_cycles
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_slew_chart
```

Eleven tests passed. Main CPU seconds were 25.69 for fit, 19.75 for screening, 422.92 for the 76 camera records, 133.68 for verification, 4.79 for motion diagnostics and .57 for the equal-duration check. Total 607.40 from unrounded records. This excludes process startup outside the recorded intervals, inspection, the chart and tests. Overall usage is unknown.
