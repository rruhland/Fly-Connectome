# CL2132 · Powered returns at recorded host timing

**Retain the timing test and reject a rate increase for deployment.** In the ordinary historical simulations CL2130 at 16/8 produced 13 triples in 64 offers. An earlier motor with the same rate allowance produced 12. At 8/4 neither produced a triple. The first half-second after expiry still contained a median 70 mm of simulated blade travel at 16/8. The result depends heavily on the actuator and tilt assumptions. **No hardware was run or changed.**

[Interactive replay](response.html) · [Full results](RESULTS.md) · [Registered comparison](PROTOCOL.md) · [Additional interruption stress](HOLDS.md) · [Tests](../../tests/test_clock_power132.py)

## Which change helped?

Each cell counts offers with at least one / two / three / four consecutive powered returns. The first physical contact is excluded. Each counted hit must have local upward speed above 50 mm/s, then reach 45 mm of both rise and clearance above the moving disk at the same instant before the next contact, loss or expiry. Waits count as zero. Higher adds 160 mm to the simulated release height. The eight familiar releases recur under eight [inferred desk settings](../cl2048_desk_fit/README.md). The final row has 16 different simulated installations and 128 offers. These are development comparisons with many shared inputs.

| Condition | CL2130 16/8 | 16/8 reset | CL2130 12/6 | CL2130 8/4 | CL2123 8/4 | CL2123 16/8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ordinary](ordinary.json) | 54 / 29 / 13 / 6 | 54 / 29 / 12 / 5 | 47 / 15 / 6 / 0 | 35 / 1 / 0 / 0 | 33 / 2 / 0 / 0 | 54 / 30 / 12 / 4 |
| [Higher](higher.json) | 44 / 38 / 13 / 7 | 44 / 39 / 12 / 6 | 47 / 37 / 12 / 5 | 48 / 16 / 0 / 0 | 48 / 18 / 0 / 0 | 44 / 38 / 11 / 2 |
| [Ordinary, delayed](delayed.json) | 51 / 24 / 10 / 4 | 48 / 24 / 9 / 5 | 46 / 14 / 5 / 1 | 30 / 1 / 0 / 0 | 30 / 2 / 0 / 0 | 48 / 24 / 11 / 5 |
| [Higher, delayed](latehigh.json) | 46 / 39 / 13 / 7 | 46 / 38 / 12 / 5 | 47 / 33 / 13 / 5 | 48 / 14 / 0 / 0 | 48 / 16 / 0 / 0 | 46 / 38 / 11 / 2 |
| [Ordinary, regular intervals](paced.json) | 54 / 30 / 14 / 7 | 54 / 29 / 12 / 6 | 47 / 15 / 6 / 0 | 35 / 1 / 0 / 0 | 33 / 2 / 0 / 0 | 54 / 28 / 13 / 5 |
| [Higher, regular intervals](pacedhigh.json) | 44 / 38 / 19 / 10 | 44 / 38 / 18 / 7 | 46 / 36 / 17 / 7 | 48 / 16 / 0 / 0 | 48 / 18 / 0 / 0 | 44 / 38 / 17 / 6 |
| [Earlier attachment](legacy.json) | 53 / 33 / 10 / 3 | 53 / 33 / 10 / 2 | 48 / 24 / 9 / 3 | 39 / 9 / 1 / 0 | 36 / 7 / 0 / 0 | 53 / 33 / 8 / 0 |
| [Higher, reversed tilt](tilt.json) | 24 / 11 / 4 / 0 | 24 / 10 / 2 / 0 | 29 / 15 / 2 / 0 | 32 / 8 / 0 / 0 | 32 / 8 / 0 / 0 | 24 / 11 / 2 / 0 |
| [Changing response](change.json) | 61 / 16 / 5 / 1 | 63 / 13 / 5 / 1 | 75 / 21 / 2 / 1 | 68 / 16 / 7 / 4 | 68 / 18 / 4 / 0 | 63 / 14 / 2 / 0 |

* **Allowance and acquisition.** The columns marked 8/4, 12/6 and 16/8 give the maximum step and change of step per read, in encoder counts. [CL2123](../cl2123_lift_bank/README.md) uses the earlier fixed blend. CL2130 uses the [acquired motor](../cl2130_power_practice/acquired.npz). At ordinary height, raising its allowance alone took pairs from two to 30 and triples from zero to 12. The new 16/8 motor with its optical association frozen also made 12 triples. Carrying the association added one. Moving only CL2130 back to 8/4 produced one pair.
* **Memory.** Each installation starts with the same acquired weights and empty memory. The [nine optical response weights](../../scripts/continual/face_lesson96.py) learn during play. Only eligible attempts can pass their updates to the next offer. Reset relearns from zero each attempt. Frozen disables these updates and reverse flips the sign of their prediction. The earlier movement curve remains fixed. The CL2111 comparator in the full tables uses the earlier frozen CL2107 motor with the same upturn cue. Every comparison used the same optical upturn and the same activation time per offer. The first offer was identical for carry and reset throughout.
* **Causal effect.** In ordinary timing, carrying changed issued targets in 50 offers relative to reset. All 50 subsequently showed different simulated readback. Two triples were gained, one was lost. Omitting the best installation leaves a net loss of one. Carry earned two triples on the first offer, two on the second and nine on the remaining six offers across installations. Reset matched the first two counts. In higher drops 44 issued histories and 43 readback histories differed, with a net gain of one triple from one installation. No condition reached eight consecutive returns.
* **Clock.** With CL2130 at 16/8, regular active spacing produced 19 higher triples, versus 13 with recorded spacing, receipt stages and interruptions. At ordinary height the counts were 14 and 13. Delaying every write acknowledgment a further 9 ms reduced ordinary triples to ten, below the earlier 16/8 blend's eleven. Cutting interrupted runs at the last acknowledged action leaves 12 ordinary and 12 higher triples. At 25 / 50 mm, counts are 14 / 13 ordinary and 13 / 11 higher.
* **Body and attachment.** Reversing only the fitted tilt at the higher release reduced 16/8 pairs from 38 to 11. At 12/6 they fell from 37 to 15. The fitted normal depends on spin and camera alignment. It has no independent angle validation. Keeping ordinary height but using the earlier CL2092 attachment gave ten triples at 16/8, equal to resetting and below freezing at 13.
* **Changing response.** The mixed-height [CL2127](../cl2127_pitch_share/README.md) setups change actuator response and add 9 ms on writes on offers five and six, then restore them. Eight setups use their ordinary release, eight the higher release. One of 128 offers never activated. At 16/8, carry gained three pairs over reset but lost two openings and had exactly the same five triples. During the 32 changed offers it made six pairs with no triples. The earlier 8/4 blend made five pairs and one triple. At the earlier rate, CL2130 made the most triples overall on these arms, seven. At 12/6 it made the most openings and pairs, 75 and 21, but only two triples.

## Why the movement matters

Each issued reference stayed within ±34 counts of home. The simulated joints often moved farther. The ordinary 16/8 peak reached 76.8 counts, and changing installations reached 93.8 counts. Both are extrapolations from a [response model](../cl2079_wrist_clock/README.md) that missed abrupt shoulder reversals in the later physical recordings. These estimates cannot certify a stop or a speed. In the replay's ordinary first offer the final elbow target was −18 while the simulated elbow was still near +61. The center traveled 137.5 mm in the next half-second and another 8.9 mm in the following half-second.

| Simulation | Shoulder turns | Speed rad/s | Jerk rad/s³ | Jerk / speed s⁻² | Over ±50 | Early mm, median / p90 / max | Late mm, median / p90 / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary CL2130 16/8 | 61 | 0.514 | 275 | 554 | 21 | 70.0 / 102.1 / 137.5 | 4.8 / 8.8 / 11.2 |
| Ordinary CL2130 12/6 | 26 | 0.307 | 190 | 623 | 0 | 29.7 / 43.5 / 56.0 | 2.1 / 2.8 / 3.5 |
| Ordinary CL2130 8/4 | 9 | 0.192 | 123 | 642 | 0 | 17.6 / 28.2 / 34.8 | 1.2 / 1.7 / 2.0 |
| Ordinary CL2123 8/4 | 1 | 0.173 | 117 | 679 | 0 | 10.8 / 19.1 / 21.2 | 0.8 / 1.3 / 1.5 |
| Higher CL2130 16/8 | 49 | 0.509 | 257 | 515 | 12 | 65.7 / 99.4 / 154.0 | 4.6 / 7.7 / 10.2 |
| Higher CL2130 12/6 | 37 | 0.33 | 189 | 574 | 0 | 37.6 / 52.2 / 56.1 | 2.7 / 3.3 / 3.6 |
| Higher CL2130 8/4 | 1 | 0.211 | 122 | 575 | 0 | 20.4 / 27.9 / 35.6 | 1.5 / 1.8 / 2.1 |
| Higher CL2123 8/4 | 3 | 0.191 | 122 | 639 | 0 | 15.5 / 24.4 / 35.2 | 1.2 / 1.6 / 2.1 |
| Changing response CL2130 16/8 | 106 | 0.472 | 234 | 507 | 30 | 65.3 / 122.4 / 158.8 | 4.4 / 9.1 / 32.5 |
| Changing response CL2130 12/6 | 93 | 0.321 | 179 | 561 | 0 | 44.8 / 53.7 / 65.7 | 2.9 / 3.5 / 3.8 |
| Changing response CL2130 8/4 | 23 | 0.211 | 122 | 580 | 0 | 23.9 / 34.1 / 39.3 | 1.6 / 2.1 / 2.3 |
| Changing response CL2123 8/4 | 22 | 0.197 | 125 | 640 | 0 | 19.9 / 29.9 / 38.2 | 1.4 / 1.9 / 2.2 |

Abrupt shoulder turns count opposite consecutive changes of at least two counts each at active read times. Jerk and speed use a common two-second 30 Hz grid including the idle and any remaining hold. A lower ratio can coexist with higher absolute jerk and more reversals. The blade path sums three-dimensional increments at native physics samples after expiry, first 0–500 ms then 500–1,000 ms. The first interval can include a pending final acknowledgment. For a timing fault, movement between the last acknowledgment and expiry is recorded separately as `coast`. The blade can continue to flex after little visible joint travel.

**What if every update could be the last?** In the [extra analysis](holds.json), a separate field copy held the target from each of 29,363 active acknowledgments for one second. Across the four schedules and four players, Pearson correlation with first-half-second path was 0.68 to 0.83 for the Euclidean gap between accepted pitch targets and sampled encoders. It was −0.12 to 0.17 for the latest target step and 0.13 to 0.41 for the latest encoder change. The branch at the final acknowledgment matched the original retained trajectory sample for sample. The largest early path on changing installations was 165.3 mm at 16/8, 76.8 mm at 12/6, 46.9 mm at 8/4 and 47.4 mm with the earlier blend. The gap merits testing as a public training signal. These are descriptive correlations among related samples. They do not establish that shrinking the gap would preserve the powered returns.

## Interpreting the clock

The [adapter](../../scripts/continual/clock_power132.py) uses [CL2092](../cl2092_ready_clock/README.md) reactive waiting, rolling projected optics and the recorded active schedules for public Desk 65 trials 51–58. Only available marks, sampled joints, references and receipts enter the player. The simulated field holds the previous target until acknowledgment and returns measurements at the consuming sample time. Every attempt starts physically settled. This is a repeated-attempt test with optical learning and responsive motion within each attempt. No hidden pose, setup identifier, release height, interruption label, impact, grade or future frame is supplied to the controller.

The wait, camera completions, first status duration, physical response, attachment compliance and release are modeled. The active clock follows the public stage timing where available. Write versus retention mismatches use like-for-like stage medians. Short traces extend with nominal intervals and median stages. The ordinary 16/8 trajectories had 1,702 active reads, including 230 stage substitutions and 250 extensions. The reported 66.5 and 68.8 ms interruptions end the attempt if reached. Ordinary 16/8 had 16 such endings and 48 eligible updates. Activation preceded contact two in 63 runs by a median 139 ms among those runs. The remaining run had no second contact. The nominal-clock comparison retains reactive waits and replaces active timing with regular 30 Hz and 7.602 ms acknowledgment, without interruptions.

The standard cue here is [CL2111](../cl2111_reversal/README.md). The two test recoveries of the original CL2092 actor use its own cue solely to check that the earlier clock and field replay unchanged. The old CL2092 score is unsuitable as a same-cue control. No new MJPG tests, protected seeds or physical sessions. The evidence supports continuing simulated study of powered corrections with less accumulated motion at **every** possible interruption, and separate blade measurement before trusting encoder settling.

## Reuse and verification

The [panel](../../scripts/continual/clock_power132_panel.py) owns the cameras and simulated body. Keep one player per installation. Create a fresh actor and camera per offer. The wrapper rolls back ineligible memory. Its simulation contexts temporarily change the rate projection inside this process, so use sequential execution or independent processes.

```python
from scripts.continual import clock_power132_panel as study

models, original, params, pins = study.materials()
player = study.source.Skill("trained_middle", models, original)
p, camera, configs = study.room("ordinary", 0)
for j, initial in enumerate(p):
    row, lesson = study.one(initial, camera(j), j, configs[j], player, params)
    print(row["power"], row["eligible"], row.get("hold", {}).get("face_mm"))
```

For a different public actor, use `clock_power132.play(initial, camera(j), j, actor, profile=(8, 4), **configs[j])` inside its own rate context. The profile checks bounds. The actor must implement `predict(observation)` and `accept(receipt)` like `field_session.Session`. Pass `idle_gap=True` for actors implementing the CL2092 gap argument. Save learning only when eligible. The optional `clock_power132_risk.receipts(initial, configs[j], row)` works on completed records for retrospective analysis. The viewer and stress never send information back to a player.

The [scalar reissue](../../scripts/continual/clock_power132_verify.py) rebuilt 248,083 public decisions and checked 5,290 paths, including every issued step, readback, memory and grade. It uses the earlier scalar actor with independently implemented rate projection and replays the same physics engine. Only identical outcomes within one offer share storage. All 16 tests passed. The [interactive replay](../../scripts/continual/clock_power132_view.py) checks the underlying grades before plotting. Its controls were exercised offline on desktop and phone layouts.

Generation and grading took 258.26 process CPU seconds for 5,760 judged attempts, or 22.3 attempts per CPU second. Reissue and [comparison](../../scripts/continual/clock_power132_score.py) took 111.53 more and the [additional holds](../../scripts/continual/clock_power132_risk.py) took 30.32. Production total 400.11 CPU seconds. These counters exclude setup outside timers, external compilation, some serialization, tests, viewer generation and development reruns. A missing batch dimension in the tilt comparison and a backward clock request during hold scoring on a wait were fixed. All panels ran again with the final code. All completed pre-fix panels matched exactly on performance, movement and reissue checks.

From the repository root, with the development Python environment, public physical branch object and prior artifact dependencies available, run the following. The two long modules accept a subset such as `ordinary` for a shorter repeat. Existing outputs are compared, with CPU times excluded.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
export PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:/workspace/scratch/cl709/cv
for module in panel score risk view tables
do
  taskset -c 2 .venv/bin/python -m scripts.continual.clock_power132_${module}
done
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_clock_power132.py
taskset -c 2 sha256sum --quiet -c artifacts/cl2132_clock_power/files.sha256
```
