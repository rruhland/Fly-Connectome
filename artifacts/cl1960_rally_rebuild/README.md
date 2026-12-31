# CL1960 · The rear drive reached three more balls but won only one

**Keep ordinary play.** The new movement won 90 of 113 matched CL914 follow-ups, up from 89 with no displaced wins. Both players made 84 legal replies across all three incoming heights. The one new award disappeared at +1 mm. Carried optical updates changed 22 action sequences compared with frozen practice but no awards. Stop before CL1102 under the [transfer plan](TRANSFER.md).

[Original protocol](PROTOCOL.md) · [Direct player](../../scripts/continual/rally_rebuild.py) · [Paired results and audit](results.json) · [Geometry](geometry.json) · [Checksums](files.sha256)

## Why try a different drive?

[CL1951](../cl1951_high_window/README.md) prepared an early forehand. On CL914 it traded two stable wins for two fragile ones. Here the shoulder waits until an incoming ball is visible. A [numerical teacher](../../scripts/continual/rally_rebuild_teacher.py) fits a rear-side family using the learned optical arm and a flight approximation. The arm turns opposite the lateral side of the forecast and rolls the wrist back toward that side, avoiding a long wrist rotation. The fit penalizes extra distance from the face center half a read early and late. It uses the normal velocity of the rotating surface patch, including minus the normal derivative dotted with the offset from center. The sign differs from the earlier rear-side diagnostic.

The player interpolates 2,798 [demonstrations](bank.npz) in flight coordinates. It predicts the upcoming optical cue and the reads remaining from the packet three reads after the first inward sight. When the first sight follows receipt by at least 16 reads, the predicted height exceeds 1.20 m and the lateral magnitude exceeds 85 mm, it begins issuing five continuous joint rates. At the cue it updates the movement or rejoins the ordinary acquired motor. A fresh rising packet after the bounce can redirect remaining rates with at least nine reads of lead. The transfer player skips that revision below 1.20 m, following a displaced CL909 win on a lower ball. Neither numerical fitting nor outcomes enter deployment. Assisted optical tracking and the historical cue, references and public receipts remain. No backpropagation.

## Native results

The [practice pilot](pilot.json.gz) left the current game out of the early predictor. CL909 cues themselves informed the movement bank. Of 159 follow-ups, 44 changed. The ordinary player won 135, the new movement without a later revision also 135 (+3/−3), and the revised movement 139 (+5/−1). Five of six high losses recovered, four at all three heights. Practice used archived CL1935 checks for the unchanged movements. The pilot reissued 375 native height and movement checks on changed inputs.

On [CL914](transfer_914.json.gz), test all 113 follow-ups in archive order. The forecast memory starts with CL909 observations and gains one lesson from each subsequent usable packet followed by a cue. It keeps 100 additional labels, changing 92 forecasts compared with frozen. Reset restores practice before every game. All players use the original optical gain history. The unchanged controls matched the historical commands, contacts and legal awards. The [scorer](../../scripts/continual/rally_rebuild_score.py) reconstructed 477 practice and 678 transfer sequences from public evidence. 570 transfer checks after merging identical tapes at a given state. No guard failures.

| CL914 player | Touch | Legal | Gained / lost | Stable | High / 44 | First six games / 15 | First follow-up / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 100 | 89 | — | 84 | 36 | 9 | 20 |
| Carry | 103 | 90 | 1 / 0 | 84 | 37 | 9 | 20 |
| Reset each game | 103 | 90 | 1 / 0 | 84 | 37 | 9 | 20 |
| Frozen after practice | 103 | 90 | 1 / 0 | 84 | 37 | 9 | 20 |
| Carry without revision | 103 | 89 | 1 / 1 | 83 | 36 | 9 | 20 |
| Carry without the height guard | 103 | 90 | 1 / 0 | 84 | 37 | 9 | 20 |

The new nominal win came on game 16, follow-up 2, zero-based game numbering. Ordinary touched this ball. Carry met it 68 mm from the center of a 76 mm face. The late revision also protected game 7 follow-up 4. High means a cue above 1.20 m. Stable requires nominal and both ±1 mm initial height stresses at fixed actions. These correlated stresses can change the later flight considerably. The original opponent, incoming state and optical packets are fixed. Further play could change under a responsive opponent and camera. No new roster, game length, cross-task retention, hardware or qualification result.

Compare all five axes from first inward read through the common duration, capped at 46 reads after the cue. Measured RMS speed changed from 1.128 to 1.121 rad/s, jerk per speed from 624 to 591 s⁻², and rapid turns from .839 to .761/s. Issued normalized RMS speed .215 to .214, jerk per speed 543 to 512 and rapid turns zero to .039/s. A rapid turn repeats a reversal within three reads, with increments above .001. Median and p95 policy time .39 and 2.59 ms for constructing the complete proposal including both late controls, excluding original action, tracking and simulation.

## Why the practice result was larger

The [post hoc diagnostic](DIAGNOSE.md) takes privileged CL1951 trajectories and the optical arm fit. The [calculation](../../scripts/continual/rally_rebuild_geometry.py) constrains pan and the shoulder orbit and allows the two remaining links to straighten freely in the pan plane. It subtracts a pan grid allowance and the wrist offsets, giving an optimistic required radius over the saved path samples. There is no constraint on face angle or outgoing velocity. Pan sign defines each side of the body. Among 649 physical contact comparisons no free minimum over both signs exceeded the recorded radius. The 480 Hz samples and optical arm are approximations.

| Nominal high losses | Rear, free | Rear after sight | Front after sight | Front, shoulder 20 reads earlier |
|---|---:|---:|---:|---:|
| CL909, median required radius on 6 | 20.5 mm | 25.7 mm | 37.5 mm | 0.0 mm |
| CL914, median on 8 | 67.6 mm | 67.6 mm | 62.7 mm | 24.8 mm |
| CL914 above 55 mm | 6 | 6 | 6 | 1 |

After sight means motion begun on the fourth read, with two additional reads allowed for onset. Illustrative pan and shoulder rates .044 and .028 rad per read exceed the maximum measured average increments .0409 and .0251 at horizons of at least ten reads under the same onset convention. They are assumptions. On CL914 the median rear estimate fell from 67.6 mm at nominal to 28.9 and 39.5 mm in the height stresses. A different shoulder start seems worth testing with a front drive. No physical impossibility follows from this model.

## Reproduction

Use table-tennis 777098c8f6d93bbb4b7ed20e516b4257f662f0c7 plus the listed additions. Retain the three plans and remove generated outputs only in a separate reproduction copy. Timestamps and CPU records affect file hashes. Approximately 92 CPU seconds including practice, native branches, scoring, geometry and five passing tests, excluding brief inspections.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1960_rally_rebuild/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_rebuild.py

# Regeneration in the separate copy
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_teacher
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_pilot
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_transfer 914
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_score
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_geometry
```
