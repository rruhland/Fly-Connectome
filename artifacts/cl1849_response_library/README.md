# CL1849 · What transfers from a population of simulated arms?

**Prior experience cut prediction error on familiar bodies, then made the first movement on a different body worse.** In 18 histories with an unannounced change, early error on repeat tasks fell from 1.438 to .807 encoder counts vs resetting. On the first changed movement it rose from 1.677 to 2.344. The same method worked almost identically with generic practice. These results support learning how an arm responds across different tasks. They give little reason to attribute that ability specifically to playing table tennis.

## Independent practice

[Simulator and split](../../scripts/continual/response_library_sim.py) · [Scoring](../../scripts/continual/response_library_score.py)

Use the bounded three-axis table motion segments from [CL651](../cl651_fresh_motion/README.md) extracted with CL1550. Train on 37 segments and hold out 39, splitting whole games and excluding overlapping point IDs. No exact shared command tapes. The 16 active requests are followed by 15 unchanged targets. Entering that hold can exceed a four-count acceleration bound. These are diagnostic inputs. [CL1851](../cl1851_body_tracking/README.md) limits actual actions.

Replay eight movements on each of 256 simulation-only arms. Independently vary gain (.76–1.12), lag (.1–2.5 reads), natural frequency (.55–2.3 radians/read) and damping (.40–.94) per joint in a second-order step response. Estimate eight coefficients on each pitch axis by regressing quantized encoder increments on issued changes with ridge 2. No Desk commands, bounce practice or Desk-derived disturbance in these hypotheses. The narrow comparison repeats the same table requests on one response law. The generic comparison uses the same artificial bodies and exposure, steering toward random goals every five reads during active motion.

Each axis initially gives equal weight to all 256 possible responses. Predict one read and two reads out assuming the present command holds. After the next encoder arrives multiply each weight by (1 + error²/4) raised to −1.5 and normalize. Return .3% of probability to the population at each read except in the uninterrupted running control. At a movement boundary, start with 30% population, 40% latest posterior and 30% mean of earlier final posteriors. No task or setup labels. Reset starts over, latest allocates both memory shares to the most recent experience, running keeps all accumulated evidence, fixed never updates. Recursive uses a continuous least-squares estimate with the empirical mean and covariance, carried across movements.

## Existing physical records

The [public pitch data](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) on 41–58 were previously inspected. Verify the measured two-read changes against CL1847. All learning here begins from the new simulated practice, including the first movement in each comparison. Grade mean absolute error in counts equally over axes, first five decisions and movements. Later commands can change. Samples follow the recorded order and actual time between reads varies.

| Desk window | Carry | Reset | Latest | Running | Fixed | Generic | Narrow | Recursive | Last speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 41 | 4.947 | 4.947 | 4.947 | 4.938 | 5.858 | 4.890 | 6.659 | 5.367 | 7.200 |
| 42–50 | 2.401 | 3.590 | 2.477 | 1.924 | 3.802 | 2.449 | 4.478 | 1.685 | 4.333 |
| 51–58 | 2.304 | 3.410 | 2.287 | 2.049 | 3.615 | 2.317 | 4.126 | 1.722 | 4.467 |

For 51–58, carry still beats reset and fixed by at least 1.032 and 1.187 counts after omitting any one activation. One-read errors 1.234 vs 1.800 and 1.976. Two-read full movement errors 1.713 vs 1.973 and 2.271. The recursive comparison did better on these three measures. The [CL1847](../cl1847_trust_receipt/README.md) isolated lookup reached 7.197 on the first movement and 1.285 on the later eight in the same early two-read units. This new prior is interesting for **first use**. Later use of the recorded arm still favors local learning. These are forecasts on recorded inputs, with no new movements on hardware.

## Repeat, change and return

Eighteen histories start independently. One slower and one quicker body per history in counterbalanced order. Use a separate integrator with command delay, gear slack, saturation and damping. At each movement boundary the simulated body starts at rest. Give no prior preparation. A denotes the initial body, B the other. Table denotes a withheld motion request, other a new generic trajectory. These are motor tests without a ball.

| Movement | Carry | Reset | Latest | Running | Fixed | Generic | Narrow | Recursive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A table | .918 | .918 | .918 | .918 | 1.018 | .919 | 1.140 | .889 |
| A other | .982 | 1.824 | .982 | .727 | 2.078 | .985 | 2.411 | .710 |
| B other | 2.344 | 1.677 | 2.357 | 3.240 | 1.876 | 2.351 | 2.169 | 3.265 |
| B table | .409 | .568 | .323 | .743 | .600 | .409 | .732 | .628 |
| A table | 1.002 | .940 | 1.266 | .939 | 1.033 | 1.002 | 1.103 | .966 |
| A other | 1.029 | 1.920 | .934 | 1.180 | 2.190 | 1.032 | 2.537 | 1.567 |
| All three repeats | .807 | 1.438 | .746 | .883 | 1.623 | .809 | 1.893 | .968 |

On repeats, one-read error was .383 vs .703 reset and .870 fixed. For the two-read target the smallest gains omitting any history were .605 and .790 counts. On returning to A, carry beats latest after all omissions by at least .216 counts but loses to reset on average. A new task on a familiar arm benefits from recent experience. An unfamiliar arm doing a familiar task needs fresh evidence. [CL1850](../cl1850_ready_posterior/README.md) tests whether that evidence is obtainable during normal preparation.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/response_library.py) · [Tests](../../tests/test_response_library.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.response_library_score
.venv/bin/python -m pytest -q tests/test_response_library.py
```
