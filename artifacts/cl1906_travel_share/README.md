# CL1906 · Saving joint travel can power a second lift

**Keep the original player.** Delaying elbow and wrist effort until the shoulder approached its lifting limit gave three more second lifts and lost one opening on 48 simulated drops. All four changes persisted with fresh camera feedback on the same releases. No extra power passed every motion check on those new images. No triples.

[![Each arrow compares two rises at the same release](rises.png)](rises.png)

On 190205 with speed-dependent damping, the blade slowed from 277 to 200 mm/s on its first powered attempt and accelerated from 120 to 253 mm/s on the next. Rises went from 88.7 and 39.8 mm to 75.0 and 52.1 mm. **Both lifts cleared both thresholds at all 13 timing shifts.** On the paired constant rebound, even 276 mm/s on the second attempt only raised the ball 36.3 mm. The same joint intervention could also spend too much of the first rise. On 190207 with constant rebound it fell from 49.3 to 42.5 mm.

## Reissuing all 24 pairs

[Plan](PROTOCOL.md) · [Direct rule](../../scripts/continual/travel_share.py) · [Reissue](../../scripts/continual/travel_share_replay.py) · [Results](results.json.gz) · [Summary](summary.json)

Use the [CL1902](../cl1902_repeat_damping/README.md) setup, launch and disjoint histories with the original optical inputs, pan, roll, stop and Ready state. Each intervention accepts the current bounded pitch proposal. For selected joints only, limit lifting to four counts per read. As the remaining lifting travel on the other joints falls from 20 to eight counts, blend toward eight counts of lift. The mean across all joints supplies the all-three control. Nonlifting requests stay unchanged. Reapply all existing command bounds and update the arm model using each intervention's simulated encoder history. Compare with freezing that model after Ready. This is a direct feedback test with prior bounce practice. No new training or deployment search.

Verify original commands, measured pitch, contacts, all 26 grades and motion before comparing. All 48 drops active and all four held recordings inactive. A power requires upward speed above 50 mm/s and a rise of at least 45 mm continuously from the second collision onward before expiry. Also grade 50 mm, summing each offer's minimum across 13 timing shifts through ±10 ms. The motion comparison uses all five axes at 30 Hz. Speeds and jerk per speed are weighted by observation intervals. Tail is whole-arm travel in the 500 ms after each expiry, holding the final reference if the recording runs out.

| Unconditional rule | Powers 45 / 50 mm | Timing floors | Open / pair | Rapid measured / issued | Measured °/s | Measured jerk per speed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 60 / 58 | 58 / 55 | 48 / 12 | 40 / 44 | 17.81 | 466 |
| Elbow + wrist | 62 / 55 | 56 / 51 | 47 / 15 | 41 / 57 | 18.11 | 443 |
| Same cap only | 58 / 54 | 54 / 48 | 47 / 11 | 41 / 50 | 15.54 | 482 |
| Same assistance only | 60 / 58 | 58 / 55 | 48 / 12 | 40 / 51 | 18.99 | 447 |
| All three | 56 / 46 | 52 / 40 | 42 / 14 | 43 / 55 | 15.65 | 492 |
| Shoulder + wrist | 63 / 56 | 57 / 50 | 46 / 17 | 44 / 54 | 16.50 | 489 |
| Original frozen | 60 / 58 | 58 / 55 | 48 / 12 | 33 / 45 | 18.11 | 461 |
| Elbow + wrist frozen | 61 / 56 | 57 / 52 | 47 / 14 | 33 / 54 | 18.19 | 437 |

Elbow + wrist earned nine vs ten on the eight first offers. Net changes by paired setup were +1, −1, +2, 0. Omitting the best erased the overall gain. Issued speed 24.13 → 23.18 °/s and issued jerk per speed 524 → 531. Mean tail .213 → .207°, peak unchanged at 1.967°. No evidence here that an online model is necessary for this effect.

## Is there a choice worth learning?

[Grader](../../scripts/continual/travel_share_score.py) · [Earlier limits](../cl1903_material_partition/COST.md)

Grant a hindsight choice on each pair among the unchanged movement and the six single or two-joint interventions. Add requirements cumulatively on each **individual** offer. Preserve every grade, then allow no extra rapid turns in either channel, then no worse measured jerk per speed within ±5% speed, then no extra tail. The last column also requires no worse issued jerk per speed within ±5% issued speed.

| Best available powers | Grades | Turns | Measured | Tail | Issued |
|---|---:|---:|---:|---:|---:|
| Share travel | 66 | 63 | 62 | 62 | 61 |
| Limits only | 62 | 61 | 61 | 61 | 60 |
| Assistance only | 60 | 60 | 60 | 60 | 60 |
| Share travel, frozen | 65 | 64 | 64 | 64 | 62 |

Using different choices for each law did not improve any cell. The two retained gains at the tail check were on 190205 and 190218 under damping. Shoulder limiting alone recovered 190218, leaving just one unique gain. Frozen had more opportunities. The prespecified evidence for a selector is missing.

## What changed with responsive cameras?

[Follow-up plan](CAMERAS.md) · [Simulation rule](../../scripts/continual/travel_share.cjs) · [Generation](../../scripts/continual/travel_share_camera.py) · [Independent check](../../scripts/continual/travel_share_confirm.py) · [Records](responsive.json.gz)

After scoring, re-render all four changed cases above on both laws, plus one pair on the remaining setup and two held controls. These are selected development cases. All used the elbow + wrist rule with the original arm learner. Check common public history through the first changed write, then independently reproduce the changed pitch tape, measured response and collisions. The first changed observations followed the first different command by three or four reads. Both holds stayed inactive. All 260 grades matched the fixed-camera intervention. Original → responsive powers 12 → 14, 50 mm 10 → 11, timing floors unchanged at 10 / 10.

Through the earlier stop on each pair, measured speed 18.12 → 18.11 °/s, jerk per speed 439 → 421, rapid turns 4 → 5. Issued speed 24.02 → 23.40 °/s, jerk per speed 481 → 505, rapid turns 7 → 9. All issued reversals on pan, shoulder, elbow, wrist and roll were 0 / 10 / 10 / 23 / 7 → 0 / 10 / 10 / 23 / 15. Measured reversals 0 / 16 / 11 / 19 / 0 → 0 / 16 / 10 / 19 / 3. Mean tail .091 → .087°.

The two gains still passing the measured jerk check lost the strict tail comparison. Increases were .000008° on 190205 and .00318° on 190218, both under one command count. The third gain on 190215 added a rapid issued turn. Keep 190205 as an example of useful coordination. Test first-lift margin on separate arrivals before considering wider use. No independent transfer or hardware claim.

## Reproduction

[Tests](../../tests/test_travel_share.py) · [Plot](../../scripts/continual/travel_share_plot.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and prior artifacts. From the repository root in a separate copy with generated CL1906 outputs absent, keep both plans. Recorded CPU 127.82 s including 22.38 s reissue, .53 s summaries, 70.92 s responsive generation, 32.41 s verification and 1.59 s plotting. Totals use unrounded costs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.travel_share_replay
.venv/bin/python -m scripts.continual.travel_share_score
.venv/bin/python -m scripts.continual.travel_share_camera
.venv/bin/python -m scripts.continual.travel_share_confirm
.venv/bin/python -m scripts.continual.travel_share_plot
.venv/bin/python -m pytest -q tests/test_travel_share.py
```
