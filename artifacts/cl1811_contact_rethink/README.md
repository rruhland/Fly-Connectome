# CL1811 · Can a low blade use its front rim to return difficult shots?

**Keep the current players.** Three of the 15 arrivals that defeated every [CL1802](../cl1802_table_horizon/README.md) intervention now have legal returns in native simulation. All three needed offline search with privileged error measurements. None of the chosen motions survived even the three initial height tests. The two rescues of previously untouched balls each won at just two of 41 heights. A separate direct learner on high shots is evaluated below.

[Optical plan](PROTOCOL.md) · [Local teaching](NATIVE.md) · [Edge-on test](SIDE.md) · [Direct control](DIRECT.md) · [Results](results.json) · [Checksums](files.sha256) · [Tests](../../tests/test_contact_rethink.py)

## Same first opportunity, different surface

Use all 228 historical follow-ups from CL914 and CL1102. Start at the same first inward assisted camera reading. The same CL909-trained early preparation runs until the ordinary cue. A public estimate of a tangential miss exceeding 55 mm flags 71. The other 157 stay unchanged. A height test keeps every issued command fixed and shifts the incoming ball vertically at that first reading by −1 or +1 mm. The dense test takes 41 heights including nominal at 50 μm spacing. All are correlated interventions on one input.

Fourteen of the 15 never rescued in CL1802 were forecast low. The folded shoulder and elbow were already near their lower limits. Flexing the wrist could lower the blade and turn it nearly horizontal. On such a blade the ball could hit the forward rim. The [offline optical teacher](../../scripts/continual/contact_rethink.py) aims the blade so the first surface normal points along the impulse required for a midtable flight. The corresponding ball center lies a ball radius along that normal from the outermost point of the disk in that direction. Rotation can affect speed there. Compare targeting the flat face with the same movement and clock budget. Both use a learned optical body, the earlier CL909 tracking model, 64 starts and 30 rounds of numerical probes, without backpropagation or access to native trajectories. The [native runner](../../scripts/continual/contact_rethink_native.py) independently verifies the reissued grades and reproduces each original and CL1802 synchronized reference.

| On 71 warnings | Contacts | Nominal legal | All three | Saved / displaced vs early |
|---|---:|---:|---:|---:|
| Early | 43 | 29 | 22 | 0 / 0 |
| CL1802 synchronized, ungated | 50 | 33 | 26 | 4 / 0 |
| New face teacher | 40 | 19 | 14 | 0 / 10 |
| New front rim teacher | 50 | 8 | 2 | 1 / 22 |

On the 15 never rescued, only one early shot touched. The new rim teacher touched ten. Seven went forward, all seven went down. Median absolute shoulder and elbow angle differences between measured and estimated near contact were .089 and .061 rad. These are approximate, using linear continuation to the nearest reported contact and an encoder sample after the integration step. Median exit error was 5.78 m/s. Extra reach alone did not produce a legal return. [All proposals and nominal measurements](trials.json.gz).

## When actual errors are available

The [local teacher](../../scripts/continual/contact_rethink_search.py) fits a linear relation between smooth changes to joint displacement and drive and the measured errors in contact geometry and speed. It uses actual incoming ball position, velocity, blade center, axis and motion from the simulator. For each arrival and each approach, eight rounds of 21 nominal trials. Keep misses. Check up to 16 distinct legal tapes per arrival ranked by landing near midtable at the two extra heights. Pick the first passing both, otherwise the highest ranked nominal winner. Independently reissue each pick at all 41 heights. The [edge-on teacher](../../scripts/continual/contact_rethink_side.py) turns the blade to hit midway through the thickness of its cylindrical wall. Small changes of position along that surface may rotate the impact normal more slowly than at the sharp edge. [Face and rim records](search.json.gz) · [Sidewall records](side.json.gz).

| Target | Contacts / 2,520 trials | Legal trials | Arrivals won / 15 | All three / selected candidates |
|---|---:|---:|---:|---:|
| Flat face | 25 | 0 | 0 | No candidates |
| Front rim | 1,577 | 177 | 3 | 0 / 48 |
| Sidewall | 1,620 | 10 | 1 | 0 / 10 |

![Award and arrival height at each shifted start](contacts.svg)

The selected nominal contact radii were 74.8–75.7 mm on a 76 mm disk. Rotating toward the sidewall on 11364 kept the ball center within the blade's 12 mm thickness along its axis at 31 of 41 approaches. Awards rose from five to 14 on that arrival. Only the rim design rescued 7010 and 12843. Their CL1802 early movements missed entirely.

The vertical range measured near the blade was **19.5–24.4 mm for 2 mm initial variation**. The change happened before blade contact. On each tape project the last incoming pre-impact position along its measured velocity to that tape's nominal contact depth. All 164 samples required less than 3 ms of linear extrapolation. This native result includes a table bounce and discrete contact timing. It does not establish the same amplification on a physical table. The [analysis](../../scripts/continual/contact_rethink_score.py) reconstructs every search update, counterfactual command and selection from the stored data.

All four selected movements touched the ball at all 41 heights. The [descriptive check](breakdown.json) estimates the closest surface normal from the incoming center and measured cylinder. Across the three front rim movements the median angle to the desired impulse was 0.9–4.5° on awards and 13.7–22.7° on faults. On the sidewall movement these figures were 1.5° and 3.1°. This is an association with departure. The check cannot separate the effect of angle from collision phase or speed.

## Direct control on high shots

The one high case among the original 15 and other overflights motivated a separate development test. Use all **29** warnings with forecast height above 1.20 m at y = −1.53 m. Combine the same early motor and optical revision with smooth changes in displacement and drive speed, reflected for the two sides of the table. Perturbations favor rotating pan and roll together while counter-rotating the wrist against the other joints. [Offline practice](../../scripts/continual/contact_rethink_direct_native.py) crossed 96 changes and the unaltered early motion at three heights on each case, 8,439 native trials. Learn the difference in average reward versus unaltered movement for each change. A [direct readout](../../scripts/continual/contact_rethink_direct.py) gives more weight to practice examples near the current public forecast and issues the best positive change. It uses the existing CL908 learned clock, has no court or teacher call at decision, and keeps all earlier commands. Selection is at the ordinary cue. The original four-read revision still affects only subsequent commands.

Train on the 13 CL914 examples for the 16 CL1102 tests, and conversely. No shared launch IDs between panels. Preserve all other early commands. Independently verify every distinct selected movement across the three heights. These are acquired responses on reused development panels, without online updates. The direct test was planned after the rim results. Neither the action family nor the threshold was evaluated on unseen development histories.

| Direct readout | Changes / 29 | Contacts | Legal | All three | CL914 / CL1102 legal on all 228 |
|---|---:|---:|---:|---:|---:|
| Early | 0 | 16 | 13 | 8 | 92 / 91 |
| Paired reward | 27 | 16 | 12 | 7 | 92 / 90 |
| Constant preference | 16 | 16 | 12 | 7 | 92 / 90 |
| Rolled associations | 21 | 16 | 12 | 7 | 92 / 90 |

All three changes displaced 3118 leg two. The paired correction earned 23/41 on it vs 24/41 early. No gains. Over 228 approaches, 182 nominal and 167 at all three heights versus 183 and 168 unchanged. All four earned nine of the 15 follow-ups in the first six starts of each panel. For comparison, the front rim optical teacher earned seven then nine.

[Inspecting all the perturbations](../../scripts/continual/contact_rethink_breakdown.py) shows why no selector could recover an original high loss at nominal. On 16 such losses × 96 changed movements there were 196 nominal contacts and **zero legal returns**. Four formerly untouched shots had at least one new contact. The same choices earned 592 returns on the −1 mm starts and 439 on the +1 mm starts, covering ten and eleven of 16 arrivals respectively. This subset was selected for previous nominal failure. These counts demonstrate sensitivity on difficult cases and cannot estimate the general effect of height shifts. On 13 previous nominal successes there were 725 nominal awards across the same changes. [Full practice and test data](direct.json.gz).

## Movement and decision

Use the minimum nominal length per arrival across compared movements. Across the 71 optical comparisons rapid measured reversals were 23 early, 44 CL1802 synchronized, 83 face and 54 front rim. RMS jerk rose from 449 to 556 rad/s³ for rim at RMS speed 1.095 to 1.149 rad/s. Across the separate 29 high-shot comparisons, the paired readout increased measured rapid turns from 11 to 14, RMS speed from 1.151 to 1.215 rad/s, jerk from 394 to 426 rad/s³ and jerk per speed from 342 to 350 s⁻². Issued rates had zero rapid turns throughout the two comparisons. Further all-axis details are in results.json under pilot.motion and direct.motion. A rapid turn repeats a reversal within three reads, with magnitudes on both sides exceeding .001. These isolated windows do not measure post-play settling.

**Reject both interventions.** The low edge did change what could be returned. The sensitivity of the departure makes this a poor target for direct imitation as tested. Before more motion tuning, assess whether observations after the table bounce can distinguish the vertical displacements above early enough to redirect the blade, and test the residual change in exit direction at matched timing. No new full games, hardware, player or launcher changes, sealed starts or qualification. All simulator-only quantities stay in the evaluation and explicitly privileged offline search. No backpropagation.

## Reproduction

Use table-tennis revision fe33ffc80 with these additions and earlier pinned inputs, from the repository root. Commands use the same environment as CL1802.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1811_contact_rethink/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_contact_rethink.py
```

For regeneration work in a disposable copy. Remove only the relevant output per command. Use the archived earlier inputs for the later stages. Each stage pins inputs, including CPU times in earlier outputs, and writes exclusively. For new timing records compare quantitative fields, commands, grades and fitted values before changing any downstream digest in that copy. The score reader and tests require no simulator setup.

```sh
taskset -c 3 .venv/bin/python -m scripts.continual.contact_rethink_native
taskset -c 3 .venv/bin/python -m scripts.continual.contact_rethink_search
taskset -c 3 .venv/bin/python -m scripts.continual.contact_rethink_side
taskset -c 3 .venv/bin/python -m scripts.continual.contact_rethink_direct_native
taskset -c 3 .venv/bin/python -m scripts.continual.contact_rethink_score
taskset -c 3 .venv/bin/python -m scripts.continual.contact_rethink_breakdown
```

Nine tests passed. Recorded CPU times were 76.28, 82.40, 58.66, 199.87, 2.27 and 1.18 s for those six commands and 3.61 s for the final tests. Total 424.27 s using unrounded times. Excludes inspection, partial tests, an analysis dry run that found differing hit-array lengths for unchanged controls and final serialization after the internal timestamps. The analysis reads nominal contact only, including on unchanged controls. Usage cost unavailable.
