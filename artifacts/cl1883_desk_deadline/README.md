# CL1883 · How much time remains after seeing the ball rise?

**The seven usable Desk intervals were much shorter.** At 40 ms assumed image age, the median remaining time to the next visible low was 96 ms. [CL1882](../cl1882_depth_rescue/README.md) provided 202 ms on the same optical measure. Even the most favorable of the three Desk ages yielded 126 ms, below the simulated lower quartile. The learned reach starts too late to change this early landmark. Test the first powered strike separately on [shorter flights](../cl1884_short_flight/README.md).

![Time remaining at the first confirmation](budget.png)

Read the public [Desk 65 numeric records](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). No new movement. Require a retained point, relative radius strictly between .65 and 1.45, and a gap below both neighbors and 3.8 held radii. A low becomes visible on the read confirming it. The historical player differed. There are no physical contact labels or exposure timestamps on Desk. Activation, mark retention and records may all select favorable observations.

| Panel | Retained pair / offered | Third visible | Median interval ms | At least eight reads | Median ms left | Physical ms left |
|---|---:|---:|---:|---:|---:|---:|
| Desk, assuming 40 ms | 7 / 8 | 2 | 192 | 2 | 96 | unknown |
| Earlier combined | 108 / 120 | 94 | 300 | 75 | 181 | 185 |
| Fresh lively | 24 / 24 | 18 | 312 | 23 | 202 | 200 |

The [initial audit](results.json.gz) compares original simulated host stamps against physical contacts. This comparison puts 91/108 and 18/24 pairs outside a 50 ms tolerance. The [clock audit](CLOCK.md) matched each delivered host mark to recorded exposure samples. Replacing stamps with exposure midpoints removed **all** such discrepancies. Two of 110 earlier activated physical second contacts still lacked a pair. Median host time minus midpoint at the second low was 59.5 and 58.8 ms, while the local delay input was 40 ms. Use [exposure results](exposure.json.gz) for physical comparisons and retain the host-stamp discrepancy as evidence about the clocks. Eight reads is only a rough proxy for entry. Three earlier entries and one fresh entry fell below it. A 266.24 ms interval falls just short. Using all readable Desk marks gave eight pairs and a median interval of 224 ms.

## Changes to motion

On the 24 responsive drops compare the first changed command, measured difference of half an encoder count on any pitch joint and 1 mm depth difference using the nominal Ready linearization. The learned reach vs base triggered seven times. Median changes after activation on those seven came at 400, 467 and 533 ms. None preceded the second physical contact. Three depth changes preceded a third contact on the 18 trajectories reaching one. This is a correction aimed at a later strike. Against **fixed** body calibration the corresponding changes preceded the second physical contact on 23, 22 and four drops. Comparing simulated elapsed times with each of the seven Desk second-low budgets, no depth change from the new reach preceded any budget at any of the three ages. These cross-comparisons establish timing overlap only.

Initial audit 2.55 CPU seconds. Follow-up 7.06 including reproduction and tests. To rerun the [clock calculation](../../scripts/continual/desk_deadline_clock.py) use the original results file with its pinned CPU receipt. Run `.venv/bin/python -m scripts.continual.desk_deadline_clock` and `.venv/bin/python -m pytest -q tests/test_desk_deadline_clock.py`. Append `--record` to the clock invocation only to generate the two follow-up outputs in a copy missing those two files. The commands below regenerate the original host study separately.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/desk_deadline.py) · [Tests](../../tests/test_desk_deadline.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.desk_deadline
.venv/bin/python -m pytest -q tests/test_desk_deadline.py
```
