# CL2072 · When should a high drive tilt or move toward the rim?

**Retain both the combined correction and the unconditionally held movement for responsive tests.** On 138 distinct high arrivals, the original earned 122 legal returns, holding the movement earned 128, and adding one correction earned 132. The combined correction kept every nominal win of both references. It won all seven perturbations on 98 arrivals against 99 for the held movement. The initial [study criteria](PROTOCOL.md) failed against that control. Keep the standard player unchanged.

[Public controller](../../scripts/continual/rival_arc72.py) · [Paired trials](../../scripts/continual/rival_arc72_trial.py) · [Summary](summary.json) · [Checksums](files.sha256)

## Protecting face contact and net clearance separately

CL2068 found that the first observed rising velocity could induce a bad downward reset. Yet rejecting a true downward revision could send a centered return short. Here the held control continues the original high stroke through the first revision. On a forehand it tracks the precomputed path within the existing limits. On a rear drive it retains the initial rate sequence.

Fit tracking from 597 measured samples on CL1979 joint high approaches. For that one committed motion predict joint lag, then intersect the predicted blade with the incoming flight after four more public reads. A first-order estimate uses ball velocity and the velocity and tilt of the blade at the predicted crossing. Beyond 52 mm off center, move toward the ball, reducing downward corrections. If the predicted net crossing is below 1.01 m, add up to 0.058 rad of upward tilt. Solve once for a regularized translation and tilt that limits changes in contact time. Spread the joint changes with a fifth-degree smooth step and clip rates at the original limits. The controller searches no alternative movements. Failed measurements leave the held stroke in place.

The policy uses direct joints, a previously acquired kinematic model and the earlier public optical measurements. Training uses no hidden state or backpropagation. There is no new online learning here. These local trials use archived public packets, including the extra reads. A responsive camera could observe a different packet once the arm diverges. Evaluate that possibility separately before trusting gains in play.

## Matched trials

Each cell reports nominal legal returns / wins counting all seven conditions / arrivals won in all seven. Perturb the cue by ±1 mm vertically, ±5 mm laterally or ±2 ms along the incoming path. Keep each condition's nominal commands fixed for these sensitivity checks. Original commands, measured angles, contacts and nominal grades were matched against the historical controls. Original and held contact and grade also match CL2068 for the three common heights.

| Motion | Initial 107 | Additional 106 | Distinct additional 31 | Distinct combined 138 |
|---|---:|---:|---:|---:|
| Original | 94 / 651 / 67 | 101 / 691 / 78 | 28 / 193 / 21 | 122 / 844 / 88 |
| Hold through first revision | 99 / 686 / 76 | 102 / 704 / 84 | 29 / 202 / 23 | 128 / 888 / 99 |
| Center only | 101 / 686 / 74 | 105 / 708 / 84 | 30 / 204 / 24 | 131 / 890 / 98 |
| Tilt only | 100 / 687 / 74 | 102 / 706 / 86 | 29 / 203 / 24 | 129 / 890 / 98 |
| Both | 102 / 689 / 73 | 105 / 711 / 86 | 30 / 206 / 25 | 132 / 895 / 98 |
| Reverse both signs | 96 / 665 / 73 | 100 / 691 / 84 | 28 / 197 / 23 | 124 / 862 / 96 |

CL2017 earlier and next, CL2028 carry and CL2063 carry informed development. The same code and controls then ran on CL2042 earlier and next and CL1993 settle and high. These reuse the CL2017 earlier or next launch schedules. Of 106 high cues here, 75 repeated an earlier incoming flight as identified by rounded departure position, velocity and spin. The additional 31 are distinct flights within those schedules. The 966 conditions across distinct arrivals measure sensitivity of the same strokes. No independent start or fresh match was tested.

| Archive | High cues | Both vs original, nominal / all / all seven | Both vs held, same order |
|---|---:|---:|---:|
| CL2017 earlier | 24 | +1 / +2 / +2 | +2 / +2 / −1 |
| CL2017 next | 32 | +1 / +6 / +2 | 0 / +2 / +1 |
| CL2028 carry | 22 | +3 / +16 / +1 | 0 / −3 / −1 |
| CL2063 carry | 29 | +3 / +14 / +1 | +1 / +2 / −2 |
| CL2042 earlier | 29 | +1 / +5 / +5 | +2 / +3 / 0 |
| CL2042 next | 30 | +2 / +7 / +1 | +1 / +3 / +1 |
| CL1993 settle | 21 | 0 / +1 / +1 | 0 / 0 / 0 |
| CL1993 high | 26 | +1 / +7 / +1 | 0 / +1 / +1 |

The development advantage in all checks against hold was +3, falling to −1 when omitting the best launch and +1 when omitting the best history. The 31 additional flights pass the same criteria, gaining four checks over hold with two left after either omission. Across all distinct arrivals those gains were +7, +3 and +5. Against the original they were +51, +44 and +35. The omissions subtract the largest positive contribution for each measure, grouping launches from matching schedules together. All-seven success on distinct arrivals changed by +19 and −9 versus the original, +6 and −7 versus hold. The summary lists every displaced case, with shifts ordered as nominal, low, high, left, right, late, early.

## What moved the result

Continued motion recovered five prior missed contacts, reaching all 138 distinct arrivals. It accounted for 44 of 51 extra checks won. It also displaced two nominal wins. Centering rescued the earlier CL2017 game 3 forehand and pitch rescued CL2063 game 6. Centering also earned a new forehand in earlier game 6 and a rear return on CL2042 next game 16. The one displaced shifted win on the 31 distinct additions came with the lower ball in CL1993 high game 13 on its eighth follow-up.

Across all 53 distinct forehands the combined rule reached +7 nominal and +36 checks over the original. It gave +3 nominal, zero net checks and four fewer all-seven wins against hold. On the 85 rear responses it added +3 nominal and +15 checks over the original, +1 nominal and +7 checks over hold. The gains from a late correction alone are small. Responses are sensitive to the side and timing of a perturbation. Aggregate evidence does not settle which added motions can survive reactive play.

Measured RMS speed on matched approach windows was 1.265, 1.266 and 1.264 rad/s for original, held and combined. Measured jerk divided by speed was 270, 211 and 220 s⁻² respectively. Issued ratios were 445, 186 and 197 s⁻². Measured rapid reversals within three reads were 0.062, 0.037 and 0.074 per second. The 480 Hz nominal geometry checks sampled 40,221, 40,306 and 40,306 poses, minimum clearance 14.20 mm with no overlap. Four original windows stopped short. This measures sampled approaches in simulation only. No safety certification, successor result or complete-game claim follows.

## Reproduction

The recorded runs and summary used 126.19 process seconds, excluding exploratory fits and tests. With the CL1725 dependencies and published histories, verify the files in place.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl2072_rival_arc/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rival_arc72.py
```

In a separate checkout with only the three generated data files absent from this study, regenerate them in order. Timings affect file digests. Compare decoded measurements.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.rival_arc72_trial development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_arc72_trial additional
taskset -c 2 .venv/bin/python -m scripts.continual.rival_arc72_score
```
