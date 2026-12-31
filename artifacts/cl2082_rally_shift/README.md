# CL2082 · Learning a drive from where the paddle actually moved

**Keep the acquisition method for development. Reject the player.** The measured-state student gained ten of 32 historical losses and displaced two wins, both on the third shot. One additional approach intersected the simulated table. Most improvement came from the acquired movement. Suppressing subsequent writes cost one return, all on one game. The [prespecified gates](PROTOCOL.md) for preservation, clearance and attribution to learning failed.

| Historical arrivals | Prior | Measured state | Writes withheld | Reference state | Offline teacher |
|---|---:|---:|---:|---:|---:|
| CL2028 carry | 51/67 | 57 (+7 −1) | 57 | 58 | 55 |
| CL2071 carry | 68/84 | 70 (+3 −1) | 69 | 67 | 66 |
| Both wide | 58/72 | 64 (+8 −2) | 64 | 63 | 61 |
| Both rejoining | 61/79 | 63 (+2 −0) | 62 | 62 | 60 |
| Combined | 119/151 | 127 (+10 −2) | 126 | 125 | 121 |

The two sets include every prior wide and rejoin attempt, including four pending revisions. Both students and the archive returned four of the first five CL2028 opportunities and three of the first five CL2071 opportunities. Removing the most favorable launch reduced the combined net improvement from eight to seven. These are paired interventions at previously observed approaches. Earlier changes could lead to different later opportunities or end a game early. In particular one lost third shot preceded a later gain in the same archived game. No full-game, opponent coverage, physical or qualification claim.

## What the arm learned

Earlier [CL2051](../cl2051_rival_drive/README.md) tested local perturbations on 14 settled wide losses. Here we trained across all 190 CL2017 wide and rejoin movements including four pending revisions. The five-joint state and velocity measured on an unsuccessful approach still describe other balls the racket could have returned. We mapped 2,754 motion samples back to compatible incoming keys under an approximate reflection law, using the public TT1065 rotary fit and CL159 shift. A separate regression learned position error from 3,214 historical transitions. The training pool was truncated using offline contact timestamps. The teacher used five different prior postures per key and finite probes of an optical model to fit terminal joints, rate and time. No native derivative or backpropagation.

On the 32 CL2017 losses, ten offline alternatives per approach gave 11 positions with at least one legal and locally clear alternative. Nine of 17 wide and two of 15 rejoining losses were recoverable in this sample. The original minimum-cost teacher took eight and one respectively. It earned 162/190 vs 158, displacing two wide wins and three rejoin wins and intersecting the table on prior successes. A union of alternative actions describes opportunities during practice. It cannot be used for play.

The [measured](DISTILL.md) and [reference](REFERENCE.md) students each compress 4,180 training examples from CL2017. Both receive the same first four original writes and CL909-assisted optical prediction at cue plus four, with original estimate as fallback on one of 151 transfer samples. One local linear readout gives all five joint rates through a smooth terminal drive. The measured version uses the current encoder angle plus 1.5 observed increments in the address and in the teacher's travel penalty. The control uses the reference. Neither action takes a grade, branch label, native state or deployment search. Local windows use the existing assisted optical observations. They do not test changing camera observations or the ensuing rally.

The carried inverse readout used historical public encoder and reference windows through 46 observations, recovery or the last observation. It updated after wins and losses, with 1,203 and 472 transitions on CL2028 and 1,608 and 512 on CL2071. Memory resets to the CL2017 prior at each panel. Each student's own alternate trajectory was excluded from these writes. The overlay changed commands on 149 approaches. One CL2071 rejoin retained a prior award lost by the frozen comparator. The reference student tied its frozen control. No robust benefit of memory. The [independent public traversal](reissue.json) regenerated 27,098 issued five-axis vectors across 604 movements and checked every write count.

## Failure mechanisms

* **Wide.** The third-shot losses in CL2028 game 17 and CL2071 game 18 had smaller impact radii, 65→2 and 59→26 mm, yet less forward speed, 2.11→1.60 and 2.92→1.16 m/s. A CL2071 game 12 failure at predicted 395 mm lateral and 919 mm height had four paddle/table overlaps, worst −1.94 mm, among 54,109 measured-student samples. The archived comparator had three overlaps at a different arrival, worst −0.35 mm. These are local 480 Hz checks through 46 reads or earlier native termination, with no recovery certification.
* **Rejoining.** In six of 15 CL2017 rejoin losses the teacher's final observed elbow increment fell over .03 rad short of its nominal rate. The same diagnostic affected two of 18 previous transfer losses for the measured student. A large lag at cue plus four alone poorly separated failures. Ten of the 18 still missed contact. At the intended meeting time, median displacement between desired and achieved face center was 113 mm, vs 53 mm for initial readout misalignment and 44 mm for the later optical revision. Execution was the largest component in eight of ten misses and all five above 1.20 m by later optics. This [post hoc decomposition](misses.json) uses an approximate face model and incoming continuation at one time. It does not identify a causal effect or a minimum gap. Measure attainable arm pose earlier in the approach before seeking further optical improvements.
* **Motion.** On common windows before the earliest hit, issued jerk per speed rose 838→1,302 s⁻². Measured jerk per speed was 828→829, RMS speed 1.72→1.77 rad/s and rapid turns 2.71/s in both. On wide alone measured jerk per speed fell 898→807 while rapid turns rose 2.53→3.21/s. Smooth the transition at the fourth read and protect forward speed and clearance before any full-play trial.

[Results](summary.json) · [Per-approach diagnostics](delivery.csv) · [Feasibility](opportunity.json.gz) · [Historical tests](transfer.json.gz) · [Student](../../scripts/continual/rally_shift82_live.py) · [Tests](../../tests/test_rally_shift82.py) · [Checksums](files.sha256)

## Reproduction

Run in a disposable checkout retaining the three protocols and earlier studies with generated outputs absent. Timing and generated file hashes vary. Retained stages total 283.65 CPU seconds including score, reissue and diagnostic, excluding tests and exploration. One distillation job was stopped before evaluation to separate public learning windows from native grade windows.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_trial practice
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_trial opportunities
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_transfer learn
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_transfer test
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_score
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_reissue
taskset -c 0 .venv/bin/python -m scripts.continual.rally_shift82_budget
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_shift82.py
```
