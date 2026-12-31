# CL2127 · Sharing shoulder motion across a powered return

**The controller learned longer runs under simplified sensing, then lost six of the previous eleven pairs on the reconstructed desk.** It moved the shoulder away from its travel limit, but the blade often arrived too slowly for the third lift. The arm continued to move farther on a held reference. No evidence here supports a change of motor, camera or setup.

[Plan](PROTOCOL.md) · [Pilot](PILOT.md) · [Main practice](PRACTICE.md) · [Responsive transfer plan](TRANSFER.md) · [Decision](decision.csv)

## Why count shoulder reversals separately?

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) includes six abrupt shoulder reversals in recordings 51–58. All six went from decreasing to increasing counts. Each change covered at least two encoder counts in each direction on consecutive reads. [CL2122](../cl2122_motion_school/README.md) reduced measured position error but missed all six.

Replay the logged target changes at their actual receipt times in [CL2079](../cl2079_wrist_clock/README.md). Vary only how much elbow acceleration pushes the shoulder the other way. The [reaction check](reaction.json) missed **every one of these reversals** at all four strengths (−.25, .42, .65 and .85), even allowing a one-read error. The strongest model produced nine abrupt reversals across all axes elsewhere. With .42 the later mean absolute error was 2.09 counts and the average shoulder opposition index .182 vs .159 measured. An average response can be credible while the timing of individual movements remains wrong.

## What the player learns

The [direct controller](../../scripts/continual/pitch_share127.py) starts from [CL2092](../cl2092_ready_clock/README.md). It uses public side and wrist marks, encoder positions, references and actual issued commands. A new signal measures how strongly changes of shoulder and elbow speed oppose each other. For each active sample after the first, accumulate the negative product of their second differences in counts, and the square of the elbow second difference. The ratio was 89 / 1,924 in the first ten public recordings, 280 / 1,760 in the later eight and 1,451 / 15,585 on CL2092 paired desk simulations. The controller centers the ratio at .10, shrinks it with a prior of 90 squared counts and bounds its scaled value. This is an association affected by prior actions. It cannot identify force or predict an individual reversal.

Two 24-coefficient readouts see that evidence together with the current optical motion, requested and measured joint motion and recent shoulder speed. One adds common drive. The other contributes a multiple of (−1, .626, .374) to the shoulder, elbow and wrist. At rest the three height derivatives are roughly −4.94, −5.40 and −4.15 mm per degree. These proportions therefore leave total pitch and local blade height nearly unchanged **before** the existing nonlinear feedback, braking and integer constraints. All issued references stay within 34 counts of Ready, eight per read and four of rate change.

[Local action audit](actions.json). On the 1,393 active reads in the ordinary simulation, suppressing only the sharing term at that instant would change 498 issued steps. Just 15 of these changes preserved the actual pitch sum. Sharing decreased absolute shoulder steps 142 times and increased them 100 times. Removing the acceleration evidence alone would change 84. These comparisons hold the pre-read state fixed. In full closed loop the shoulder was at its travel limit on 119 of 1,393 issued steps, vs 392 of 1,523 with CL2092. Fewer saturated requests did not guarantee a successful lift.

No motor mirror, court identity, future timing, trial score or simulated state reaches the actor. Both the older CL1992 curve and the new association use only each actor’s own history. The association updates on active measurements. Only completed eligible attempts can carry it forward. The earlier curve needs a supported optical turn. Each simulated release assumes a separately supervised, settled start. Only a temporary replay or simulated trajectory is changed. No gradient, planned action, real hardware or launcher.

## What was acquired

[Population experiments](screen.json). The 80-generation pilot improved pairs on 768 development drops, 168 to 178, but lost six triples and increased jerk per speed. Increase later-return rewards and charge normalized jerk. Acquire three independent policies from zero correction with 320 generations × 22 candidates including diagnostics × 40 offers each, 844,800 simulated trajectories in total. Each uses the same seeds and final population mean. Include coupled and opposing mechanical responses and a simpler delayed side projection at 30 Hz. The CL1992 curve stays at its initial value during this practice.

On 384 further installations of eight offers each, count runs reaching one, two, three and four consecutive powered lifts. The second physical contact starts the count. A lift needs local upward blade speed over 50 mm/s and simultaneous vertical rise and clearance of at least 45 mm before expiry. The last columns count abrupt shoulder reversals and report pooled measured RMS jerk divided by RMS speed in s⁻². This practice measurement uses quantized joint feedback through at most five reads after optical expiry. Its short 50-read horizon limits streak length.

| Controller | Openings / pairs / triples / fours | Shoulder turns | Jerk / speed |
|---|---:|---:|---:|
| CL2092 | 2611 / 852 / 260 / 65 | 1013 | 644 |
| Both directions, carrying | 2519 / 1088 / 391 / 166 | 489 | 653 |
| Reset | 2532 / 1081 / 395 / 168 | 515 | 654 |
| Frozen association | 2534 / 1079 / 395 / 160 | 549 | 656 |
| Reverse association | 2523 / 1066 / 376 / 153 | 585 | 655 |
| Share only | 2586 / 734 / 201 / 53 | 511 | 619 |
| Lift only | 2268 / 979 / 334 / 148 | 1189 | 688 |
| Opposite sharing | 1382 / 489 / 113 / 43 | 1747 | 714 |
| Common only, trained | 2535 / 1083 / 398 / 150 | 1115 | 680 |
| Fixed association, trained | 2507 / 1095 / 412 / 180 | 796 | 649 |

Compared with the earlier controller the carried readout gained 345 pairs and displaced 109, gained 239 triples and displaced 108, but gained 39 openings and displaced 131. Omitting the most favorable installation leaves 231 extra pairs. The longest run was five. Against reset, carrying the association gained 43 pairs and displaced 36 but gained 25 triples and displaced 29. Total returns 4,177 vs 4,189 reset. Acquiring with the association fixed at zero reached 412 triples. Using a common lift alone after matched training also reached 398 but more than doubled abrupt shoulder reversals vs the full learner.

## What survived the actual clock

The paired side and wrist projections now move with the arm. Reuse the CL2092 reactive idle, consuming read, actual recorded active stage timing, approximations for missing stages and logged interruptions. The delayed column adds 9 ms at writes. Both historical panels repeat the same eight reconstructed drops under eight candidate models. Five waits without activation remain in each denominator. The new panel uses 16 fresh eight-offer rooms, changing the fitted body, frequency, reaction and delay on drops five and six then restoring. Include normal CL1992 updates except for the completely frozen control. No evaluation labels enter memory.

| Controller | [Desk 64](desk.json) | [Delayed 64](delayed.json) | [New 128](fresh.json) |
|---|---:|---:|---:|
| CL2092 | 44 / 11 / 4 / 0 | 44 / 9 / 1 / 0 | 87 / 33 / 10 / 4 |
| Both directions, carrying | 41 / 5 / 1 / 0 | 41 / 4 / 1 / 0 | 90 / 33 / 12 / 1 |
| Reset | 42 / 5 / 1 / 0 | 40 / 4 / 1 / 0 | 90 / 33 / 12 / 1 |
| Frozen association | 42 / 5 / 1 / 0 | 40 / 4 / 0 / 0 | 90 / 33 / 12 / 2 |
| Reverse association | 42 / 5 / 2 / 0 | 40 / 4 / 0 / 0 | 88 / 34 / 11 / 3 |
| Fully frozen | 45 / 6 / 0 / 0 | 42 / 1 / 0 / 0 | 85 / 34 / 12 / 4 |
| Share only | 42 / 8 / 0 / 0 | 43 / 6 / 0 / 0 | 82 / 29 / 6 / 2 |
| Lift only | 43 / 8 / 2 / 1 | 45 / 5 / 2 / 2 | 88 / 33 / 10 / 4 |
| Opposite sharing | 39 / 7 / 1 / 0 | 44 / 8 / 1 / 1 | 70 / 21 / 7 / 1 |
| Common only, trained | 44 / 9 / 2 / 1 | 41 / 9 / 2 / 1 | 85 / 32 / 9 / 4 |
| Fixed association, trained | 41 / 6 / 1 / 1 | 39 / 5 / 1 / 0 | 87 / 35 / 9 / 3 |

Reset clears the new association between attempts. Frozen suppresses it completely. Reverse changes its sign after centering. Share only and lift only suppress one term of the full readout during play. Opposite reverses the shoulder term. Common and fixed are independently acquired controls. The fully frozen control suppresses both forms of learning. In ordinary Ready, 42 issued histories differed from reset, 39 with a later measured difference, yet no pair was gained and one opening was lost. All first offers matched reset.

Against CL2092 the full controller recovered two openings and displaced five, losing six prior pairs and three prior triples without gaining any. The first and second sets of eight offers each lost one pair. The simulated ball reached a third contact 27 times vs 37. Median upward speed at these contacts fell from 65 to 20 mm/s and simultaneous rise and clearance fell from 16.6 to 12.7 mm. Under extra latency, five prior pairs were lost and none recovered. Cutting evidence on interrupted attempts at the last acknowledged target leaves four pairs on both timing panels vs nine and eight for CL2092.

On 128 new attempts, both controllers reached 33 pairs. The learner gained six and lost six. It reached 12 triples vs ten earlier, yet omitting the best room erased this advantage. It earned 136 total lifts vs 138 for CL2092, with one run of four vs four runs reaching at least four. Shoulder reversals increased from 17 to 25. Reset reached the same 90 / 33 / 12 / 1 as the learner with 17 abrupt shoulder reversals. During the 32 attempts with an abrupt change both reset and carried controllers earned four pairs, equal to CL2092. Before / after the change the pair counts were 19 / 10 vs 21 / 8 earlier. At 50 mm the learner reached 32 pairs vs 30 earlier, at 25 mm 45 each. No run reached eight and the primary criteria for MJPG testing failed.

### Movement

Average issued and measured RMS speeds in rad/s, then average issued and measured jerk per speed in s⁻² on a uniform 30 Hz two-second grid. The last two columns give abrupt shoulder reversals on active readbacks and mean joint-space travel in nominal counts over the 500 ms after expiry. Report files include each axis and active duration separately. The ordinary learner raised shoulder jerk per speed from 464 to 613 even as abrupt shoulder reversals fell from two to one in 44.46 vs 48.78 seconds of active feedback.

| Schedule | Issued speed | Measured speed | Issued jerk / speed | Measured jerk / speed | Shoulder turns | Hold travel |
|---|---:|---:|---:|---:|---:|---:|
| Desk CL2092 | 0.224 | 0.178 | 690 | 525 | 2 | 7.84 |
| Desk carrying | 0.236 | 0.191 | 679 | 544 | 1 | 14.54 |
| Desk reset | 0.236 | 0.19 | 671 | 543 | 0 | 14.2 |
| Delayed CL2092 | 0.224 | 0.18 | 688 | 520 | 2 | 9.07 |
| Delayed carrying | 0.239 | 0.195 | 675 | 529 | 0 | 15.65 |
| Delayed reset | 0.238 | 0.193 | 680 | 533 | 0 | 15.37 |
| New CL2092 | 0.252 | 0.213 | 650 | 521 | 17 | 14.15 |
| New carrying | 0.256 | 0.214 | 665 | 535 | 25 | 12.82 |
| New reset | 0.255 | 0.214 | 662 | 536 | 17 | 12.37 |

## Why did the short practice results differ?

First activation arrived at a median 140 ms in the paired desk estimates vs 167 ms in the short practice screen. [Timing diagnosis](DIAGNOSTIC.md) used the same historical mechanics in approximate practice with eight optical noise repetitions per case. With learning off, the new policy still earned fewer pairs under all three optical cuts. Earlier 47 vs 74, usual 54 vs 85, later 64 vs 82, out of 512 per condition. [Full timing results](phase.json).

[Physical factor exchange](FACTORS.md) kept the same control weights and approximate sensor draws. Replacing only historical tilt and normal with their practice counterparts changed the pair comparison from 54 vs 85 to 78 vs 69. Going the other way changed practice from 198 vs 131 to 123 vs 139. Changing just the ball’s release state or just the contact, spin and compliance block preserved the sign of the difference in both cases. Some more favorable pair counts also cost openings. [Results](factors.json).

### What is known about the real angle?

The eight [CL2048 hypotheses](../cl2048_desk_fit/README.md) are **effective fitted settings**. Their tilts span about +0.4° to +6.9°. The main practice distribution of −4° to +1° covered little of that range. CL2048 replayed earlier measured encoder motion, initialized a ball from three side marks and compared projected offsets and the timing of two approximate lows. Only Desk 65 activations 51–54 determined a shortlist out of 4,099 candidates. One candidate from each of eight tilt magnitude, spin magnitude and speed-dependent restitution strata was retained. These are neither eight independent physical installations nor a probability distribution. A 6.12° model with spin +1.12 rad/s and a .40° model with −25.19 rad/s each matched three of four later recordings. The latter had lower error on those four. The earlier fit can also use marks after activation.

Ready v3 numeric [frames](../../scripts/continual/field_receipts.py) carry side face centers, ball marks and wrist marks. The registered blade center and radius and measured joints do not identify grip alignment or camera roll. Relative motion is observable. An original unoccupied side image can show the circular face outline. [CL1994](../cl1994_ready_orientation/README.md) recovered a normal from the projected ellipse to .085° mean error with a level simulated camera. It also found eight cases with identical pixels in both views despite a 5° change of tilt. [Earlier visible descents](../cl1998_descent_reference/README.md) may help establish gravity for a later release. A level reference and repeatable mount plus direct views of the rim under load would help distinguish a grip change from camera roll or spin. This comparison neither observes nor recommends a physical angle.

### Separate range follow-up

[Locked after the first comparison](RANGE.md). Two new, shorter acquisitions varied only the distribution of training tilt between them. Both moved the training depth cut earlier, increased the cost of lost openings and started from zero correction. The widened range trades two degrees on the negative side for coverage up to +7°. The familiar desk was used in diagnosis. A new 64-offer comparison therefore checks different simulated releases and camera streams.

| Range study | [Wider 1,536](range.json) | [Narrow 1,536](range.json) | [Paired desk 64](transfer.json) | [New paired 64](transfer.json) |
|---|---:|---:|---:|---:|
| Widened | 1119 / 327 / 102 / 23 | 1331 / 522 / 136 / 31 | 37 / 13 / 0 / 0 | 52 / 16 / 0 / 0 |
| Widened, reset | 1124 / 342 / 97 / 16 | 1345 / 532 / 139 / 24 | 39 / 13 / 1 / 0 | 52 / 14 / 0 / 0 |
| Widened, frozen association | 1122 / 336 / 103 / 14 | 1340 / 533 / 151 / 31 | 38 / 13 / 1 / 0 | 52 / 16 / 0 / 0 |
| Narrow | 1117 / 298 / 121 / 64 | 1274 / 603 / 250 / 135 | 41 / 7 / 2 / 0 | 52 / 17 / 2 / 1 |
| CL2092 | 1097 / 322 / 118 / 40 | 1318 / 536 / 175 / 72 | 44 / 11 / 4 / 0 | 52 / 19 / 0 / 0 |

On short offers in the broader range, widening the training range added 29 pairs vs narrow training but lost 19 triples. In the previous practice range it lost 81 pairs and 114 triples. On the paired desk it gained nine pairs and displaced three vs the narrow fit. Compared with CL2092 the wider fit gained four and displaced two, with no advantage left after omitting the best room. It lost seven net openings and all four triples. It reduced measured jerk per speed to 499 vs 525, had one abrupt shoulder reversal vs two and traveled 3.65 vs 7.84 counts on hold.

On the new paired offers, the wider fit gained two pairs without displacement vs reset. Suppressing the association altogether tied its 16 pairs. Against CL2092 it gained two and lost five. Jerk per speed was 572 vs 569 and shoulder reversals two each. Hold travel improved to 11.64 vs 17.60 counts. Widening coverage alone did not reliably improve sustained bouncing. Any follow-up should keep both the normal and spin uncertain while evaluating motion through the hold. There is still no reason to prefer the carried estimate.

## Checks and reproduction

[Actor](../../scripts/continual/pitch_share127.py) · [Practice](../../scripts/continual/pitch_share127_train.py) · [Ready trials](../../scripts/continual/pitch_share127_panel.py) · [Tests](../../tests/test_pitch_share127.py) · [Checksums](files.sha256)

The [independent scalar test](verification.json) replayed 192 practice trajectories and 5,226 active steps, matching joint proposals, motion, histories and all three grades. Across the main and secondary Ready panels the [auditor](../../scripts/continual/pitch_share127_score.py) reissued 139,136 decisions and recomputed measurements and grades on 3,424 trajectories. The unchanged desk controls matched the prior histories. All 16 tests passed. Production counters total 701.93 CPU seconds, excluding setup outside timers, compiler processes, tests and development checks.

To recreate the study in a separate checkout, retain the plan files and remove only generated CL2127 results there. Use the repository dependencies, C++17 and the pinned public Desk 65 objects. Run the commands below from the repository root. Timing fields and dependent file hashes may differ on another machine.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
for phase in fit "train full common fixed" screen verify stress "panel desk delayed fresh" "score desk delayed fresh" actions phase factors range test
do
  taskset -c 2 .venv/bin/python -m scripts.continual.pitch_share127_$phase
done
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_pitch_share127.py
sha256sum --quiet -c artifacts/cl2127_pitch_share/files.sha256
```
