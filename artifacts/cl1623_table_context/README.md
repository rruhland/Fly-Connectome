# CL1623 · Five opening strokes drew both a miss and a legal return

[Protocol](PROTOCOL.md) · [Active runs and intervention](../../scripts/continual/table_context.py) · [Scoring](../../scripts/continual/table_context_score.py) · [Reissue](../../scripts/continual/table_context_verify.py) · [Trials](trials.json.gz) · [Results](results.json) · [Independent audit](verification.json) · [Tests](../../tests/test_table_context.py) · [Hashes](files.sha256)

**Keep the five matched openings for testing different endings after the same preparation. Keep the player unchanged.** All six selected historical failures were complete misses. A new opponent reply after the identical opening stroke produced five legal returns and one fault after contact. Exchanging the first four commands of the next stroke between the two branches, with bounded correction over four more, preserved every hit and award but sharply increased reversals. A prediction based on the rival paddle lost to rotated labels.

## Native conditions

[CL1617](../cl1617_recovery_forks/README.md) had no complete misses. Use the six [CL914](../cl914_stroke_replication/README.md) carry and [CL1102](../cl1102_inward_play/README.md) original starts where the first follow-up missed completely. Use the original reply seed and the seed six positions later within the same panel. Launch and camera history through opening contact stay matched. Restore each player's prior optical memory from its own original archive. Keep the native TT2260 opponent, CL909 direct joint movements and live camera feedback in simulation. Stop at the second arm award or end of the point. The initial serve receives no credit.

All six original trajectories reproduced the archived commands, public inputs and native events through that cut. All 12 opponent replies used their first choice and landed legally. The independent native replay of each active camera run matched the event digest. The table lists control ticks from launch. Delayed mask is the first two-pixel difference between valid rival centroids with two ticks added to exposure. Arm outcomes are for the second stroke.

| Panel | Opening | Second stroke, original / new | Recovery +4 | Delayed mask | Arm award receipt | First unequal input | First unequal command |
|---|---:|---|---:|---:|---:|---:|---:|
| 914 | 13551 | Miss / legal | 102 | 112 | 138 | 144 | 156 |
| 1102 | 12062 | Miss / contact fault | 94 | 100 | 129 | 148 | 171 |
| 914 | 11294 | Miss / legal | 98 | 96 | 126 | 144 | 157 |
| 1102 | 10669 | Miss / legal | 108 | 112 | 146 | 166 | 186 |
| 914 | 10318 | Miss / legal | 92 | 96 | 128 | 132 | 144 |
| 1102 | 11882 | Miss / legal | 88 | 96 | 128 | 132 | 140 |

The player had identical public input through receipt in all pairs. Every first difference was in the ball packet. The delayed mask led it by 32–54 ticks, median 42, but distinguished only one pair by recovery +4. Two ticks are an assumed processing delay. The mask uses the existing stereo frames and the CL323 appearance assumption. It never informed the player.

## Early motion and later consequences

At each branch's own second cue take the other branch's first four commands. Over the following four apply the original commands plus one quarter of the missing net change, clipped to ±.8. Keep remaining commands and reissue from launch. This intervention uses the other trajectory in hindsight, including on the branch where its cue arrived later. It is a diagnostic only. All 12 interventions changed early commands. Three left a residual from clipping, all on original misses. The median five-axis encoder separation after eight ticks was .141 rad, maximum .351.

On both sets of 12 there were six contacts and five legal returns. There were zero saves or displacements. [Separate command replay](verification.json) reproduced every encoder readout, event digest, physical contact and placement verdict. Three reissues ended one or two ticks before exhausting the recorded tape. None required extra zero commands. A post hoc [event comparison](../../tests/test_table_context.py) found unchanged native contact times on all six touched shots. Landing points on the five wins moved 10–67 mm, median 30 mm. The next response to those changes was outside the experiment.

Motion is measured over the same 20 ticks from the second cue with one prior sample. Variation sums absolute differences over five joints. Turns count changes of sign in consecutive commands or encoder increments above .001 magnitude on both sides. RMS speed pools axes within a branch. Jerk uses second differences of measured speed at 60 Hz. Values are averages across the 12 branches.

| Motion | Original | Exchanged onset |
|---|---:|---:|
| Command variation | 1.194 | 4.177 |
| Command turns | .083 | 3.500 |
| Measured velocity variation, rad/s | 7.72 | 24.62 |
| Encoder turns | 0 | 3.833 |
| RMS speed, rad/s | 1.239 | 1.441 |
| Jerk RMS / speed RMS, s⁻² | 436 | 1,171 |

The speed changed, so this is not a speed-matched smoothness comparison. A large early error could be corrected on the five successful movements. This does not show that the original missed approaches had attainable winning endings.

## Transfer from earlier visual contrasts

Fit only on the five CL1617 opening groups. At arm award receipt take the latest valid delayed stereo rival centroids and their change over at least four ticks. Require exposures within 14 ticks. Eighteen of twenty practice shots and five of six development pairs had support. Within each practice opening subtract feature and target means before ridge regression. The targets are the sum of the first four direct commands for each joint and the later cue's lateral position and height. Compare predicted differences on the two branches of each new opening. No development labels update the model. With a missing input predict zero difference.

| Prediction | Mean action error | Mean cue error, m |
|---|---:|---:|
| No difference | 2.122 | .395 |
| Earlier rival centroids and motion | 2.032 | .339 |
| Rotated labels within each opening | 1.834 | .312 |

Errors use Euclidean distance across five summed command coordinates or two cue coordinates. The visual model beat each control on two pairs, tied one and lost three. Its reduction against no difference was 4.2%, below the 10% screen. Removing its best opening against each control left mean losses of .207 and .302, respectively. In the machine report the fields blind_wins and rotated_wins count visual wins over those controls.

## Decision and limits

These five pairs meet the predeclared minimum of two for testing a common moving preparation followed by different movements. Keep the sixth as a contact-fault control. Test whether distinct late targets can reach the missed ball while preserving the protected sibling before learning which movement to choose. A paired contrast has access to two observations of different continuations. Its score cannot establish a policy for a single arrival. Historical selection and the short horizon preclude rally, online learning, deployment or qualification claims.

## Reproduction and cost

Run from the repository root. Checks use the committed artifacts. Regenerate in a disposable checkout with the three generated data files removed. Timings and resulting hashes vary on regeneration.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1623_table_context/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_table_context.py
```

```sh
taskset -c 3 .venv/bin/python -m scripts.continual.table_context
.venv/bin/python -m scripts.continual.table_context_score
taskset -c 3 .venv/bin/python -m scripts.continual.table_context_verify
```

The active run including the crossed reissues took 145.34 CPU s and 148.11 wall s. Scoring took .47 CPU s. The first independent audit assumed the entire tape would always be consumed and stopped on the second case after 16.62 CPU s. Corrected the length check to use actual steps through the award. The completed audit took 48.42 CPU s. Two test runs took 3.02 CPU s combined. Total timed CPU was 213.87 s, leaving over 36 s of the 250 s budget for short inspection and hashing commands. No results from the interrupted audit entered the report.
