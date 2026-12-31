# How much more can these arms do?

**There is room for better control under the same joint limits.** Across the [64 CL2049 MJPG offers](../cl2049_desk_stress/README.md), the acquired player's identical receipts succeeded twice in succession under all three response assumptions on six offers. An offline teacher found such motion on 14, including ten triples and two runs of four. No hardware action was taken. No policy can claim those scores.

## Same command, three possible responses

The teacher fixes the start and end of active control to the previous sim run on the nominal actuator, preserving all ten waits. Search uses paired mechanical outcomes for a full hypothetical movement and knows the available interval, an advantage unavailable to a controller. It does not regenerate the images or infer how expiry would change. Use smooth random rate changes, quantized at 30 Hz with the same ±34 displacement, ±8 step and ±4 change limits while active, including future braking room. Keep pan and roll fixed. The optimizer refits the distribution over rates from six of 24 candidates for 28 iterations.

Count an opening starting at the second physical collision. Every consecutive powered return needs a local blade velocity over 50 mm/s upwards and both 45 mm absolute rise and clearance above the moving face at the same instant, before expiry. A common pair must succeed on the same offer with the same commands under nominal, earlier and later responses to initial positive commands. All three started from the same reconstructed incoming states.

| Identical receipts through matched window | Open | Pair | Triple | Four | Pair at 50 mm |
|---|---:|---:|---:|---:|---:|
| CL2039 updating on nominal, replayed on all three | 29 | 6 | 0 | 0 | 4 |
| Teacher optimized for nominal only | 41 | 15 | 10 | 0 | 12 |
| Teacher trained against all three | 43 | 14 | 10 | 2 | 13 |

In the three-response comparison there were no displaced common wins through length four. The teacher using nominal alone actually found an extra pair. A common opportunity tells us which examples are worth teaching. It is neither a bound on the best movement nor evidence that this specific form of robustness training improves average play.

## Where it helped

On nominal alone the joint teacher had 45 openings and 15 pairs vs 35 and eight from the original commands. At initial impact all 54 active baseline movements were down, median −25 mm/s, vs 37 down and a median −4.9 with the teacher. Neither achieved a powered first impact. The teacher's average measured path through expiry increased 120.1→123.4 counts while held travel over 500 ms fell 11.05→9.60 counts per active case. The all-offer average includes ten more zeros. Common triples were confined to three installations. The four constant-material cases gave zero common pairs, motivating tests of effective rebound and moving blade dynamics.

The [witness](witness.json.gz) contains reissued joint positions, contacts and heights at every trajectory and assumption. [Scoring](../../scripts/continual/desk_authority57_score.py) independently reconstructed grades from dense samples, validated the actual recorded control path first, then verified every alternative bound. Saved CPU cost 64.31 seconds. The repeated eight incoming drops and hypothesized installations remain developmental. No measured physical score.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/desk_authority57.py) · [Tests](../../tests/test_desk_authority57.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.desk_authority57 nominal
taskset -c 0 .venv/bin/python -m scripts.continual.desk_authority57 joint
taskset -c 0 .venv/bin/python -m scripts.continual.desk_authority57_score
.venv/bin/python -m pytest -q tests/test_desk_authority57.py
```
