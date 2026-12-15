# CL122 · Recall after alternating between two motor skills

[Plan](PROTOCOL.md) · [Assignment and learning](../../scripts/continual/pose_context.py) · [Per-command errors](results.json) · [First contact check](../cl123_vertical_recall/README.md)

**Earlier drop experience improved one-command prediction on each of six later drops.** Starting from table practice, use the original bank if any practice posture was within .5 radians on every measured joint. Otherwise query and update a second bank, initially empty. Each bank learns CL121's movement response. The posture rule sees neither a task label nor a switch signal. It routed all 480 drop commands in each panel to the new bank and all 60 table commands to the old one, matching a supplied task label. The body poses differ substantially in these recordings.

The first sequence uses four CL017 wrist drops with changed dynamics. The second starts independently and uses CL086 wrist drops with changed dynamics, different twists, and delays. Each alternates 120 consecutive commands of a different drop with 15 one-step table probes from different rapid shots. The 60 table probes recur across panels. Predictions precede each observation and its write. Every role uses the original controller's actions throughout.

| Error in mrad | CL017 first drop | Drops 2–4 first five | All 480 | CL086 first drop | Drops 2–4 first five | All 480 |
|---|---:|---:|---:|---:|---:|---:|
| Posture or supplied task | .831 | .397 | .588 | .980 | .534 | .760 |
| Clear second memory each drop | .831 | .535 | .721 | .980 | .774 | .951 |
| Freeze both | 1.108 | .557 | .988 | 1.021 | .774 | 1.108 |
| Single bank | 1.093 | .551 | .803 | 1.025 | .654 | .892 |
| CL005 magnitude split | 1.111 | .498 | .802 | 1.185 | .702 | .957 |
| Cold each block | .831 | .535 | .721 | .980 | .774 | .951 |
| Half response | 1.108 | .557 | .988 | 1.021 | .774 | 1.108 |

The early recall gains over resetting were 26% and 31%. They remain positive when omitting any one later drop. Against pooling, the full sequences improved by 27% and 15%. A stricter reading of the pooled criterion restricts all four drops to their first five commands. This gives .750 vs .653 on CL017 and .733 vs .779 on CL086. **Neither meets 10% on this stricter reading.** The stored pass flag uses all 120 commands for the pooled comparison. CL123 separately checks the stricter interpretation.

On 60 table commands, the prior predicted at 1.503 mrad, the alternating learner scored 1.456, and a cold learner resetting each 15-command block scored 7.145. The same probes after writing their labels scored 1.374. Clearing only the second memory preserved exactly the same table results. This establishes isolation and recall of earlier drop movements in a favorable pose separation. The first drop uses an empty memory. There is no improvement from table training on that drop relative to cold and no behavioral retention evidence. The scorer took 2.65 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.pose_context
.venv/bin/python -m pytest -q tests/test_pose_context.py
```
