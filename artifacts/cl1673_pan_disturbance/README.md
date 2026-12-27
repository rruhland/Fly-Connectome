# CL1673 · A one-count disturbance erased the 30-return game

**The long run did not repeat.** On [CL1665](../cl1665_inertial_release/README.md) start 7377 the updating arm had earned 30 legal returns against eight with ordinary recovery and eleven with the fixed response. Moving the pan reference by one encoder count for a single read after the first award produced 11 updating, 14 ordinary and ten fixed. The opposite sign gave 17 updating, five ordinary and 15 fixed. The sign of the apparent advantage over ordinary reversed on one of the two tests.

[Protocol](PROTOCOL.md) · [Active games](../../scripts/continual/pan_disturbance.py) · [Scoring](../../scripts/continual/pan_disturbance_score.py) · [Plot](../../scripts/continual/pan_disturbance_plot.py) · [Tests](../../tests/test_pan_disturbance.py) · [Tapes](games.json.gz) · [Results](results.json) · [Hashes](files.sha256)

## What changed

Start each game from launch in the ordinary native arena against TT2260, with live camera feedback. Restore the original CL914 optical history up to that start for all three controllers, and CL1665's own earlier joint-response history for the updating player. Keep updating on each new trajectory. Each sign starts from the same earlier memory. The optical estimates inside the game and the later reactive opponent placements remain free to differ. No cross-trial updates.

Choose the largest gain and two largest losses of the adaptive player against ordinary. The first public near award after the zero-credit serve fell in a hold on every selected nominal run. At this award the evaluator changes the pan reference one count (2π/4096 rad or .088°) either way, then cancels that displacement on the next 60 Hz write. The ordinary player itself requests the exact cancellation. Avoid applying it twice. The assigned disturbance and trial identity stay outside the controller. Public encoders and references keep reporting the movement. This is a scale test in continuous simulation with the original command bounds. It gives no estimate of how frequently real errors of this kind occur.

![Distances from each player's own nominal landing at successive legal return depths on 7377](landings.svg)

On 7377 the original positive disturbance produced a peak measured pan difference of .636 count. The arm was only 2.22 × 10⁻⁸ rad from its nominal pose at the second cue. Its second, third and fourth legal arm landings moved 58 nm, 6.66 µm and 89 mm in the table plane. Those first distances describe numerical simulation sensitivity, far below useful physical precision. All six games on this start had the same second cue time as their undisturbed counterpart.

A post hoc check separates a response learned during this movement from ordinary feedback. After the cancellation both adaptive trajectories first changed a later command by more than 10⁻¹⁰ at the second recovery, read 198. The first different public camera estimate came at 350 or 398. Substitute only the undisturbed adaptive coefficients at that recovery and hold the disturbed inputs fixed. The maximum change of cumulative reference is .000169 or .000173 count. The rigid control has zero coefficient effect but its first changed write also comes at 198. These calculations concern one readout. They give no causal score attribution to the coefficient update.

## Matched scores

Read each cell as ordinary / updating / fixed. Each trajectory continues through actual arm failure. Serves add zero. Opponent failures would preserve the run. The undisturbed column repeats the prior study. The signed columns come from separate active runs with that same opponent draw.

| Start | Undisturbed | +1 count | −1 count |
|---|---:|---:|---:|
| 7377 | 8 / 30 / 11 | 14 / 11 / 10 | 5 / 17 / 15 |
| 7823 | 11 / 4 / 4 | 12 / 15 / 8 | 16 / 6 / 12 |
| 10309 | 14 / 9 / 12 | 14 / 33 / 12 | Unrun |

Each selected start reversed the nominal updating versus ordinary ordering on the positive sign. Both negative tests retained the ordering. The last game on the positive sign finished beyond the 440 CPU-second launch cutoff, so the negative sign on 10309 was never started. Across five matched triples ordinary made 61 returns, updating 82 and fixed 57. The 33 alone supplies 19 of the 21 net extra returns over ordinary. This selection concentrates large changes and weights starts differently. These results describe sensitivity, without estimating improvement on unseen starts. Keep the original comparison and test motor changes over matched disturbances before treating one long rally as robust.

All 15 reached four. Four ordinary, four updating and five fixed reached eight. No opponent faults. The opponent used alternate selections once each against the updating 17 and 33. Relative to each player's repeated nominal scores, ordinary gained twelve and lost three, updating gained 37 and lost 32, fixed gained 16 and lost one. Rapid measured turns per second were 3.70, 1.37 and 1.64 at RMS speeds 1.24, 1.11 and 1.13 rad/s. No speed-matched or real-arm inference.

Every command was reissued offline. Public prefixes, canonical event digests through the disturbance and restored references matched. No independent native replay. Two initial checks stopped before retaining data, first on the cancellation check and then on direct event equality. Canonical comparison passed. These checks cost 54.35 CPU seconds. Active play cost 458.81, above the original combined target with verification. Two scores including the nominal tie label fix, tests, partial checks and plot cost 23.20 more, totaling 536.36 excluding brief inspection.

## Reproduction

Use the committed CL1665 artifacts and run from the repository root. To regenerate, remove only the CL1673 games, results and plot from a disposable checkout. The CPU cutoffs can yield different prefix lengths on other machines.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1673_pan_disturbance/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_pan_disturbance.py
# Regeneration only
(ulimit -t 470 && taskset -c 3 .venv/bin/python -m scripts.continual.pan_disturbance)
taskset -c 3 .venv/bin/python -m scripts.continual.pan_disturbance_score
taskset -c 3 .venv/bin/python -m scripts.continual.pan_disturbance_plot
```
