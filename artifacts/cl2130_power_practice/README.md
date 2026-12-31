# CL2130 · A learned player earns three on 15 ordinary desk offers

**Changing the simulated command range made the largest difference.** At ordinary height the earlier blend reached three consecutive powered lifts on 0/64 at 8 / 4, then 14 at 16 / 8 with identical weights. The trained direct player reached 15 with experience and 15 with it cleared between attempts. At +160 mm, carrying experience earned 20 triples versus 18, while losing two pairs. The modeled blade can keep traveling **149 mm vertically after the controller stops**. Do not use these simulation profiles on hardware.

## What changed

The [offline teacher](../cl2128_velocity_room/README.md) used exact physical state. Here every movement comes from public image estimates, measured joint positions, prior references and timing. The player reuses the acquired rates and [optical upturn](../cl2111_reversal/README.md) and learns a new set of 48 feedback weights by evolution. Each action is a new three-axis request, with pan, roll and gripper unchanged. A [nine-step association](../../scripts/continual/face_lesson96.py) updates with the measured image motion of the blade after issued commands, including on losses. Freeze the older curve memory. Start fresh per installation. Compare carrying the association, clearing it only between drops, freezing it throughout, and reversing its readout. The CL2123 general blend is frozen when used as a baseline. The CL2111 fixed motor is an additional check.

Numbers such as 16 / 8 refer to the increment in target position and the change in that increment in encoder counts per read. At 30 Hz that is about 1.41° per read with nominal reference slew up to 42.2°/s. Actual movement can differ dramatically. The 34-count limit applies to the target alone. The real data checked in CL2128 had **no** later differences over 8.1 counts. All results at larger increments extrapolate. The [simulated controller](../../scripts/continual/power_practice130_panel.py) changes these two research bounds in an isolated context. It retains the other receipt and optical checks. No hardware, firmware, profile or live launcher changes.

## Closed-loop comparisons

Each cell gives the number of offers reaching at least one / two / three / four consecutive powered lifts. Use contact two onward, upward local face speed >50 mm/s and simultaneous rise and separation ≥45 mm. A miss, early loss of view or wait remains in the denominator. Count only through expiry or the end of 60 reads. No player reached eight in these windows.

| Player | Command limits | Ordinary, 64 | +160 mm, 64 | +160 mm MJPG, 32 |
|---|---|---:|---:|---:|
| CL2111 fixed | 8 / 4 | 28 / 1 / 0 / 0 | 48 / 13 / 0 / 0 | 27 / 14 / 0 / 0 |
| Earlier blend | 8 / 4 | 31 / 1 / 0 / 0 | 48 / 17 / 0 / 0 | 27 / 14 / 0 / 0 |
| Earlier blend | 16 / 8 | 50 / 24 / 14 / 5 | 44 / 36 / 18 / 4 | — |
| New carrying | 8 / 4 | 32 / 1 / 0 / 0 | 48 / 15 / 0 / 0 | — |
| New carrying | 12 / 6 | 44 / 15 / 5 / 0 | 47 / 35 / 19 / 6 | 27 / 24 / 14 / 7 |
| New carrying | 16 / 8 | 50 / 24 / 15 / 6 | 44 / 36 / 20 / 10 | 24 / 22 / 15 / 9 |
| Clear between attempts | 16 / 8 | 50 / 23 / 15 / 6 | 44 / 38 / 18 / 4 | 24 / 22 / 13 / 8 |
| Frozen | 16 / 8 | 50 / 24 / 14 / 6 | 44 / 37 / 17 / 4 | — |
| Reverse | 16 / 8 | 50 / 24 / 9 / 4 | 44 / 37 / 15 / 10 | — |

The first two columns of results use projected camera signals in the same eight physical interpretations of eight real releases. The third regenerates both moving views as MJPG on four of them. Development evidence shares releases and body assumptions. The camera result at 12 / 6 preserves every earlier opening and adds 14 triples. At 16 / 8 three openings were lost. Both new players earned 74 powered lifts in total on that image panel. In the 16 / 8 comparison with clearing history there were three triples gained and one displaced on images, one gained and one displaced on ordinary projected drops. At the stronger 50 mm threshold the carrying player still earned 15, 20 and 15 triples respectively. Its first offer in each repeated interpretation earned 8/8 openings on ordinary drops and just 1/8 higher. The same initial release repeats across interpretations. These cannot estimate a new user's first attempt.

## Motion

On ordinary offers the blend at 8 / 4 and new player at 12 / 6 and 16 / 8 had mean normalized jerk 667, 627, 551 s⁻² and 5.1, 7.9, 9.2 quick measured turns per second. Median vertical path in the 500 ms hold for active offers was 8.3, 29.3, 69.6 mm. Maximum 21.3, 49.1, 148.6 mm. At 16 / 8 the peak instantaneous speed reached the modeled 100°/s limit. On higher MJPG drops median travel was 3.6, 39.2, 79.7 mm. Normalizing jerk by speed can conceal large absolute motion. A smaller ratio alone is inadequate. Check settling and abrupt interruptions separately. The controller takes the first permitted optical turn in simulation. **This observation cannot establish a free ball or human clearance.**

## Broader practice

[640 populations](acquired.npz), [separate action checks](checks.json) and [3,072 later offers](screen.json) use approximate projected cameras, 96 reads, six drops on each of 512 setups and a different activation and expiry approximation. After read 50 the noise timing pattern is reused with jitter and fresh image noise. At 16 / 8 the carrying player earned 1,782 openings, 888 pairs, 263 triples, 98 fours and six eights. Earlier blend at 8 / 4 earned 1,930, 651, 133, 25 and zero. Clearing memory at 16 / 8 earned 1,797, 857, 264, 101 and four. At 12 / 6 carrying earned 2,007, 797, 252, 101 and 11. There is **no consistent advantage in triples from carrying experience**. Retain the intermediate movement for study. Reject simple promotion of the larger range.

5,088 active proposals in accelerated practice verified against Python and dense court replay. Reissued 78,720 responsive decisions independently and replayed each full motion and hold. Earlier fixed actions and grades matched. 881.47 CPU seconds including image rendering. [Ordinary](height-0.json.gz) · [Higher](height-160.json.gz) · [MJPG marks and histories](pixels.json.gz).

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/power_practice130.py) · [Tests](../../tests/test_power_practice130.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.power_practice130_train verify
taskset -c 0 .venv/bin/python -m scripts.continual.power_practice130_train fit
taskset -c 0 .venv/bin/python -m scripts.continual.power_practice130_screen
taskset -c 0 .venv/bin/python -m scripts.continual.power_practice130_panel 0 160 pixels
taskset -c 0 .venv/bin/python -m scripts.continual.power_practice130_score
.venv/bin/python -m pytest -q tests/test_power_practice130.py
```
