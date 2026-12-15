# CL104 · Giving the same strike another 200 ms

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/advance.py) · [Recount](../../scripts/continual/advance_score.py) · [Scores](results.json) · [Starting states](../cl103_reach_audit/README.md)

**Earlier preparation gained five reliable shallow arrivals and displaced five.** The first panel went from five to eight and the second from nine to six. Three gains on CL098 and two on CL101 met the criterion for studying when to prepare. There is no case here for always starting early.

Each entry counts arrivals with at least one qualifying action. Each reliable action had to win at all nine initial ball heights, nominal and up to ±1 mm at quarter-mm spacing. Failure at nominal or an endpoint ended further checks. These perturbations are at the common earlier cut. They test sensitivity along one dimension.

| Earned shots | Direct | Normal teacher | Early teacher | Either teacher | Any of the three |
|---|---:|---:|---:|---:|---:|
| Shallow contact of 35 | 17 | 23 | 25 | 25 | 25 |
| Shallow legal | 11 | 20 | 22 | 22 | 22 |
| Shallow reliable | 5 | 14 | 14 | 19 | 20 |
| Deep legal of 10 | 10 | 10 | 10 | 10 | 10 |
| Deep reliable | 6 | 10 | 9 | 10 | 10 |

Both teachers have the exact future path and prescribed strike clock. Normal keeps the intervening recovery. Early starts its ramp 12 controls sooner. Both see the same sampled postures, deadline and requested rates. Of 35 shallow arrivals all had a geometric proposal with sufficient estimated leverage. The simple travel estimate found one on 31 at the normal time and 35 earlier. We retained the union before diversity sampling. The estimate assumes no-load joint speeds and ignores tracking lag. All ten remaining contact misses, including three fixture endings, stay in the sample. No physical impossibility follows.

Across 763 paired shallow targets, contact rose from 264 to 391, legal from 124 to 179 and reliable from 47 to 65. The latter hides 43 gains and 25 losses. Original #2 was reliable even though neither teacher found a reliable alternative. All 45 direct action replays matched the recorded contact and legal outcomes. A first exact-zero assertion on the idle gripper rejected floating point noise. The full rerun allowed magnitudes below 1e−12.

The 2,085 nominal trials plus stress checks cost 4,959 native evaluations and 223.82 CPU seconds. These are isolated counterfactuals with hindsight. No streak or deployed policy credit. [CL105](../cl105_exit_speed/README.md) tests speed and [CL106](../cl106_central_recovery/README.md) tests recovery.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.advance
.venv/bin/python -m scripts.continual.advance_score
.venv/bin/python -m pytest -q tests/test_advance.py
```
