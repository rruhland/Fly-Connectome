# CL2056 · Can an earlier deflection steer the next drop?

**Keep the ordinary controller.** On 224 later free drops across new pairs of opposite installations, steering from remembered lateral deflection reached six powered pairs. Ordinary reached nine. Removing the new memory, reversing its sign or exchanging measurements between installations all gave six. On the nominal fitted arm, steering reached seven pairs and the fully frozen comparison reached nine. The best finding concerns motion after commands stop.

[Protocol](PROTOCOL.md) · [Transfer plan](TRANSFER.md) · [Results](summary.json) · [Playback](../../scripts/continual/steer_flight56_transfer.py)

## What the motor learned

[CL2052](../cl2052_adaptive_drift/README.md) estimated an change in apparent horizontal velocity around the first supported optical turn, normalized by the vertical speed change and then corrected by measured pitch. It altered direct rate biases. Here a quality-weighted mean of those measurements and current camera feedback shift the coordinates used by the original [CL1992](../cl1992_edge_return/README.md) rate feedback. The current inputs are smoothed horizontal velocity, lateral offset, vertical gap and vertical speed, plus measured pitch. A 27-parameter readout adds a desired displacement bounded at 24 counts per axis. The original controller still limits the actual reference to 34 counts from Ready, 8 counts per read and a 4-count rate change. [Controller](../../scripts/continual/steer_flight56.py)

Pair each synthetic installation with one having the same free releases, signed response curve and camera schedules but opposite tilt and spin. A ball follows the same incoming path before reaching each face. Hand-eye geometry can provide current evidence. No angle calibration, unseen coefficient, phase label, reward or mirror flag enters a player. The starting joint pose is stationary and remains unchanged. Each matched installation receives no data from its partner except in the explicit swapped control. These are projection experiments. The CL1965 paired estimate can fire during a hold, so it cannot authorize movement.

**Comparison roles**

* Ordinary runs CL2039 unconditional with the original CL1992 updates. Current has a new readout acquired with the same budget using current steering observations only. Both retain the original CL1992 updates.
* Learned adds earlier signed drift. Zero runs the same learned weights while removing that drift. Frozen also removes CL1992 history, retaining all within-attempt feedback.
* First freezes the extra drift after its first usable sample. Reversed negates remembered drift. Swapped exchanges earlier valid lateral observations across each mirrored pair, retaining other measurements from each actor's own history. On CL2049, swap adjacent hypotheses instead.

## Acquisition

A [sensitivity check](PRACTICE.md) on 192 pilot releases gave 74 openings, 11 pairs and two triples with the wrist-only starting coefficient vs 74 / 10 / 0 ordinary. The first baseline offer in each half of 128 practice pairs yielded opposite measured signs in 122 pairs. Six pairs lacked complete measurements. Use six subsequent offers per half, with the same starting history for all six in this bank. Keep all 1,536 examples including 72 without timely activation. The simulated paired cue is measured while stationary. After that, practice uses a faster noisy side projection. Rank select over 128 generations of 20 proposals, the original and the running mean on 48 common later examples. Both acquisitions used the identical batches and 135,168 trajectories each with reuse. Keep each final mean. No backpropagation or teacher search at inference. [Readout training](../../scripts/continual/steer_flight56_fit.py)

On 384 subsequent releases in 32 screen pairs, with initial data in 29 complete pairs, the faster projection gave 149 openings and six pairs ordinary, 146 and five current, 136 and seven learned, 141 and seven zero, and 133 and three reversed. None reached a triple. These outcomes did not select coefficients. All following comparisons use responsive paired projections and each role's earlier completed public records.

## Consecutive powered encounters

Use [CL2031 scoring](../../scripts/continual/pitch_field.py). Starting at encounter two, require face speed above 50 mm/s upward and a simultaneous vertical rise and clearance of at least 45 mm before the next hit, loss or expiry. Clearance uses the moving face normal with a 26 mm allowance. Stop at the first failed encounter. The [CL2049](../cl2049_desk_stress/PROTOCOL.md) panels reuse eight fitted hypotheses with the same eight releases under three alternative actuator responses. The new panel uses 16 pairs of installations, eight offers each. Keep all waits.

Each cell counts openings / pairs / triples, then pairs at 50 mm. **Offers 2–8** give 56 attempts per fitted panel and 224 new attempts per role. Each role starts with empty history and sees its own sequence.

| Role | Nominal | Faster | Slower | New pairs of setups |
|---|---|---|---|---|
| Ordinary | 28 / 6 / 0 · 5 | 24 / 7 / 0 · 6 | 28 / 10 / 2 · 9 | 93 / 9 / 1 · 5 |
| Current | 27 / 8 / 0 · 6 | 23 / 8 / 1 · 8 | 29 / 10 / 0 · 9 | 92 / 6 / 0 · 4 |
| Learned | 29 / 7 / 0 · 7 | 29 / 7 / 0 · 4 | 28 / 9 / 0 · 6 | 88 / 6 / 0 · 3 |
| Frozen | 29 / 9 / 1 · 4 | 27 / 6 / 0 · 5 | 30 / 7 / 0 · 6 | 91 / 6 / 1 · 5 |
| Zero | 29 / 7 / 0 · 6 | 23 / 7 / 0 · 4 | 29 / 9 / 1 · 9 | 92 / 6 / 0 · 3 |
| First | 29 / 7 / 0 · 5 | 29 / 5 / 0 · 4 | 28 / 9 / 0 · 7 | 87 / 7 / 0 · 3 |
| Reversed | 26 / 6 / 1 · 4 | 23 / 5 / 0 · 3 | 26 / 9 / 0 · 5 | 88 / 6 / 0 · 3 |
| Swapped | 28 / 8 / 0 · 5 | 27 / 7 / 0 · 4 | 28 / 7 / 0 · 5 | 88 / 6 / 0 · 3 |

Including first offers gives 64 attempts per fitted panel and 256 new attempts per role.

| Role | Nominal | Faster | Slower | New pairs of setups |
|---|---|---|---|---|
| Ordinary | 36 / 7 / 0 · 5 | 29 / 7 / 0 · 6 | 36 / 11 / 2 · 9 | 105 / 9 / 1 · 5 |
| Current | 35 / 9 / 0 · 6 | 29 / 8 / 1 · 8 | 37 / 11 / 0 · 9 | 104 / 6 / 0 · 4 |
| Learned | 36 / 8 / 0 · 7 | 34 / 7 / 0 · 4 | 36 / 10 / 0 · 6 | 99 / 6 / 0 · 3 |
| Frozen | 36 / 10 / 1 · 4 | 32 / 6 / 0 · 5 | 38 / 8 / 0 · 6 | 102 / 6 / 1 · 5 |
| Zero | 36 / 8 / 0 · 6 | 28 / 7 / 0 · 4 | 37 / 10 / 1 · 9 | 103 / 6 / 0 · 3 |
| First | 36 / 8 / 0 · 5 | 34 / 5 / 0 · 4 | 36 / 10 / 0 · 7 | 98 / 7 / 0 · 3 |
| Reversed | 33 / 7 / 1 · 4 | 28 / 5 / 0 · 3 | 34 / 10 / 0 · 5 | 99 / 6 / 0 · 3 |
| Swapped | 35 / 9 / 0 · 5 | 32 / 7 / 0 · 4 | 36 / 8 / 0 · 5 | 99 / 6 / 0 · 3 |

## Costs on later offers

Each cell gives Learned / Ordinary mean values over all later offers. The last two columns compare just the subsets with early speed matching within 10%. Held travel is measured for 500 ms following the last reference.

| Installation | Turns/s | Jerk per speed, 1/s² | Held, counts | Matched offers | Matched held, counts |
|---|---|---|---|---|---|
| Nominal | 3.35 / 3.59 | 350.60 / 369.14 | 4.64 / 8.25 | 32 | 6.21 / 9.79 |
| Faster | 3.24 / 3.35 | 344.49 / 373.27 | 5.02 / 7.20 | 31 | 6.36 / 8.49 |
| Slower | 3.06 / 3.55 | 346.18 / 378.76 | 4.40 / 7.65 | 33 | 5.35 / 9.71 |
| New | 2.77 / 3.51 | 340.68 / 372.65 | 6.50 / 8.73 | 166 | 6.87 / 9.32 |

The [post hoc speed check](STOP.md) matched measured RMS speed over the first 15 active reads. On nominal, Learned stayed active for 30.25 reads vs 29.25 in 32 matched attempts, with less held travel on 23. On the fresh installations, it stayed active for 27.08 vs 26.34 reads on 166 matched attempts, with less held travel on 114. Whole-attempt speed remained lower there at 0.148 vs 0.153 rad/s. Among 84 new attempts where both methods earned an opening, mean held travel remained lower at 8.13 vs 10.57 counts. These simulator measurements suggest a useful change in motion. Reversing the remembered drift on all later fresh offers also reduced held travel to 5.85 counts. The reduction alone cannot demonstrate correct association. [Subset measurements](stop.json)

## Did the ball land closer?

* Each fitted panel activated on 54/64, with 46/56 later activations and no late starts. Learned had positive historical drift on all later attempts. Against Ordinary on those later offers it gained and displaced three and two pairs on nominal, two and two on faster, zero and one on slower. Removing the best single hypothesis left −1, −2, −1 respectively. Nominal second radius declined from 25.72 to 24.55 mm on 44 shared second impacts, with simultaneous height going from 52.45 to 52.03 mm.
* Fresh activated on 238/256 attempts including two late starts. All 32 first offers supplied a measurement. On later offers Learned carried positive history 110 times and negative history 114 times. It changed all 206 active command sequences vs Ordinary. Rounded measurements changed before the ordinary second encounter 183 times. It gained one pair and displaced four, gained four openings and displaced nine and lost the sole triple. Removing the most helpful matched pair left −4 pairs vs Ordinary and −1 vs Current or Frozen. Against Swapped, 204 command sequences changed and two pairs changed each way. Over the final four offers per setup, Learned reached three pairs on 128 vs five Ordinary and four First.
* In a [matched comparison](CONTACTS.md), take a repeated incoming path under both signs and require the relevant encounter for Ordinary, Current, Learned, Zero and Swapped on both signs. Compare the absolute difference between their signed lateral contact locations. These are restricted means, conditional on contact, with no feedback to an actor.

| Encounter | Matched later offers | Ordinary, mm | Current, mm | Learned, mm | Zero, mm | Swapped, mm |
|---|---|---|---|---|---|---|
| First | 103 / 112 | 2.18 | 2.17 | 2.03 | 2.17 | 2.39 |
| Second | 80 / 112 | 48.26 | 48.02 | 47.36 | 47.72 | 49.44 |
| Third | 27 / 112 | 54.92 | 54.78 | 40.40 | 51.23 | 61.26 |

[Third-contact radius](contacts.json) was 32.5 mm with learned history vs 36.8 Ordinary and 40.4 Swapped. The displacement made a difference by this stage. Mean upward speed in the same small subset fell from 38.3 mm/s Ordinary to 24.3 Learned, with simultaneous height falling from 17.4 to 16.3 mm. At encounter two, speed also declined from 233 to 218 mm/s, with height falling from 45.5 to 44.6 mm. Check whether steering and upward movement can be learned separately while retaining the standard bounds. This result gives no basis for moving to real play.

## Reproduce and inspect

From the repository root, with the CL2049 environment and earlier studies present, check hashes and run the seven [tests](../../tests/test_steer_flight56.py).

```sh
bash artifacts/cl2056_steer_flight/reproduce.sh --check
```

To record anew, use a separate copy with only Markdown and shell files retained in this artifact directory, and omit `--check`. Times vary. The [manifest](files.sha256) pins the current recordings and source inputs. The [public replay](../../scripts/continual/steer_flight56_report.py) verified 215,040 decisions across 3,248 distinct simulated trajectories. Every ordinary replay on fitted settings reproduced CL2049 commands, measured pitch, contacts and clearance. Score arrays in the summary count total then at least 1, 2, 3, 4, 8. Movement arrays list speed, jerk, jerk per speed and rapid turns/s. Contact arrays list upward speed, radius and simultaneous height. The recorded practice, simulations and verification including the contact and held-travel supplements used 494.41 CPU seconds, excluding compilation, tests, inspection and failed preflight runs.
