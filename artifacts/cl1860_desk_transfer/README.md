# CL1860 · The shoulder response missing from table practice

**The recorded shoulder exceeded the range of all 256 learned responses at about 100 ms on eight of eight activations.** Reweighting the same examples has a hard limit. A more flexible fit on earlier movements improved average prediction but missed this opposite motion too. It performed poorly on the first movement after a simulated arm change. Keep the existing players.

![Recorded shoulder increments against the highest learned prediction and forecast errors across changes of arm](response.png)

[Protocol](PROTOCOL.md) · [Summary](summary.json) · [Forecasts and optimality checks](results.json.gz) · [Clock challenge](CLOCK.md) · [Clock results](clock.json.gz)

## How much could a better choice of prior experience help?

Start with the [CL1849](../cl1849_response_library/README.md) table-practice library used for [CL1854 tracking](../cl1854_body_practice/README.md). It stores eight coefficients per pitch joint per simulated arm. Multiply them by the current and previous seven issued changes to predict the next change in the encoder. A nonnegative mixture with weights summing to one can give any prediction between the extreme values. This remains true when the weights depend on the entire earlier history.

Use [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) activations 51–58. The third measured shoulder increment was **+1 count on every activation**. The highest available prediction was negative on seven and +.25 on 56. The plot uses the signed direction of the public encoder. Negative pitch usually raises this paddle. One count is .0879°. Across the first five increments, twelve of forty were more than one count outside the entire shoulder interval, two more than two counts. No such misses occurred on the elbow or wrist, or on any joint in the 16 matched simulated arms.

Give the estimator all later outcomes for this diagnostic. The first row below is the best possible error with new weights at every read. The next three fit one response per joint over all eight movements. The free fit can choose any signed coefficients. The delayed population adds all impulses shifted by one and two reads, keeping an eight-read history. Numbers are mean absolute errors per encoder increment in counts.

| Hindsight fit | Shoulder early | Elbow early | Wrist early | Shoulder full | Elbow full | Wrist full |
|---|---:|---:|---:|---:|---:|---:|
| Arbitrary weights each read | .539 | 0 | 0 | .389 | .089 | .070 |
| One mixture | .815 | .950 | .832 | 1.093 | 1.018 | .804 |
| Delayed population | .313 | .935 | .832 | 1.010 | 1.014 | .798 |
| Free fit | .223 | .930 | .832 | .933 | 1.011 | .797 |

The early shoulder excess of .591 counts over the free fit stayed at least .575 after refitting without any one activation. The largest excess was .022 on eight new arms from the training family and .169 on eight using a separate integrator with gear slack and speed limits. All repeated the same issued commands. The elbow and wrist failed the .5-count screen on Desk. The full movement contains 197 increments per joint and the early window contains 40. With just five reads the last three coefficients cannot be identified.

For a check independent of the optimizer, let X contain the command histories, y the measured increments and V the stored responses. Any vector s bounded by one in absolute value gives the lower bound `y @ s − max(V @ X.T @ s)` on total absolute loss of every mixture. For a free fit require `X.T @ s = 0` and use `y @ s`. The [tests](../../tests/test_desk_transfer.py) reconstruct the data, verify these bounds and compare to the losses attained by the archived weights.

## Before fitting, with the recorded clock

Recreated all 256 training laws and recovered the original table-practice coefficients. The best mixture of exact shoulder responses had .728 early error under nominal timing. Its excess of .505 over the free fit clears the same screen narrowly. Timing at the recorded start of the write reduced the error to .690 and timing at acknowledgement to .613. Those excesses fall below .5. The recorded read intervals range from 30.74 to 35.96 ms, median 33.39. The bus timestamps are sensitivity checks. They cannot identify the instant of actuation.

A separate check lets each path pick one law in hindsight. Start at rest and compare all first five **positions**, allowing a common unknown fractional encoder phase. Allow a further offset b in the initial target relative to the starting encoder. With unit response s to the first command and nominal position f, the residual is measured position minus f minus b × s. Including the initial zero, its range must be at most one count to permit a common rounding phase. Intersect all pairwise inequalities to find the smallest absolute b. This gives rounding ties every benefit of the doubt.

| Individual shoulder paths | Zero offset | Up to one count | Unrestricted offset |
|---|---:|---:|---:|
| Desk, nominal timing | 0/8 | 0/8 | 8/8 |
| Desk, recorded write start | 0/8 | 0/8 | 8/8 |
| Desk, acknowledgement | 0/8 | 0/8 | 8/8 |
| Desk, extra delays at any of these schedules | 5/8 | 5/8 | 8/8 |
| New waves, nominal timing | 59/64 | 64/64 | 64/64 |
| Slack integrator, nominal timing | 56/64 | 62/64 | 63/64 |

All 64 wave paths passed with their own law and zero offset. With the original library the minimum compatible shoulder offsets on Desk ranged from **+5.49 to +10.16 counts** across the three clocks. These lower bounds depend on the model. The recordings do not measure preload. With extra delay all five reported zero-offset witnesses require exactly half a count of initial phase and a residual range of exactly one. Under nominal timing none of the 768 candidates has any positive rounding margin on any of the eight paths. Doubling the range allowance admits all eight with extra delay. Without it the original nominal population still admits zero at one count of initial offset.

The public record has separate command and encoder origins. It cannot establish the initial tracking disagreement or motion before activation. A delay can mimic a stationary reading. The direction could depend on earlier loading, another joint, starting motion or measurement error. [CL1817](../cl1817_motion_reserve/README.md) found a related mismatch with the bounce simulator. [CL1821](../cl1821_early_load/README.md) predicted the early sign with a simple pulse after one activation. None of these fits identifies the physical cause.

## Learning from completed movements

Fit after each completed movement using all earlier movements, with an absolute penalty of eight per unit coefficient deviation from the table-practice mean. The mixture and delayed versions have the same penalty. Freeze the free fit after activation 50, use the latest movement alone, or rotate the measured increments within each movement by one read. CL1849 carry, reset and recursive comparisons also update during the movement. Every archived CL1849 forecast in those roles was reproduced. The two-read predictor assumes the command holds, then scores what actually happened even if the next command changed.

One-read mean absolute error averages over joints, decisions then movements. The first three columns use the first five decisions. The unchanged column pools 258 individual joint decisions with zero requested change in 51–58. Other joints may still be moving. The last column uses the first five two-read forecasts on 51–58.

| Method | 41 | 42–50 | 51–58 | All reads 51–58 | Unchanged | Two reads |
|---|---:|---:|---:|---:|---:|---:|
| Free | 3.593 | .804 | .894 | .997 | .805 | 1.736 |
| Mixture | 3.593 | 1.017 | 1.050 | 1.025 | .821 | 2.007 |
| Delayed | 3.593 | .928 | .967 | 1.002 | .804 | 1.848 |
| Frozen | 3.593 | .804 | .933 | 1.006 | .831 | 1.911 |
| Latest | 3.593 | 1.473 | 1.268 | 1.115 | .860 | 2.264 |
| Shifted labels | 3.593 | 1.927 | 1.652 | 1.361 | 1.019 | 2.863 |
| CL1849 carry | 2.973 | 1.281 | 1.234 | 1.077 | .850 | 2.304 |
| CL1849 reset | 2.973 | 1.960 | 1.800 | 1.195 | .870 | 3.410 |
| Recursive | 3.252 | .896 | .966 | .988 | .782 | 1.722 |

The free fit predicted **zero** for the third shoulder change on all eight. Its early shoulder error was .468 vs .997 with a mixture. Elbow worsened from 1.251 to 1.312 and wrist tied at .901. The combined advantage over a mixture held on all eight, with at least .134 count remaining after omitting any one score. At one count of early mean error it gained one success against the mixture and three against carry with no displacements. Against recursive it gained and lost none. It improved seven of eight errors over recursive but only by 7.5% on average, below the declared 10% screen. The two-read, whole-movement and unchanged-request scores favored recursive.

On the same command inputs with eight unannounced switches to the next simulated integrator at 51, early error on the first change was **2.202 free vs 1.594 carry and 1.293 reset**. Over four movements away it was 2.109 vs .951 carry and .863 latest. On first restoration at 55 the free fit scored .372 vs 1.171 carry, 2.528 latest and .315 frozen. The fit retains useful information while adapting too slowly. There were eight simulated pairs sharing bodies, with the new and original arms starting from rest each movement.

**Next experiment.** Preserve delayed and opposite-direction stresses separately. In simulation, vary initial tracking error and residual motion independently, supplying only the preceding ordinary Ready target and encoder history. Require the learner to predict the third through sixth changes in both directions before using any estimate to alter movement. The recorded starts lack that history. The comparison does not establish better bouncing, transfer to a new skill, real-time operation or readiness for physical use. No hardware, live software, standard controller, stop, sealed start or qualification changes.

## Reproduction

[Estimator](../../scripts/continual/desk_transfer.py) · [Scoring](../../scripts/continual/desk_transfer_score.py) · [Clock](../../scripts/continual/desk_transfer_clock.py) · [Figure](../../scripts/continual/desk_transfer_plot.py) · [Files](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with the pinned public Git object available locally. This run used Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.11.2. From the repository root, verify the archived results with the following commands. To record in a separate copy, remove only the four generated outputs there and add `--record` to the three study commands, in order. The writers refuse replacement.

```sh
sha256sum --quiet -c artifacts/cl1860_desk_transfer/files.sha256
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -B -m scripts.continual.desk_transfer_score
taskset -c 1 .venv/bin/python -B -m scripts.continual.desk_transfer_clock
taskset -c 1 .venv/bin/python -B -m scripts.continual.desk_transfer_plot
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_desk_transfer.py tests/test_response_library.py
```

21 new and four related tests passed. Final recordings, verification runs and the final test suite used 135.95 CPU seconds on one worker, excluding development checks. Numerical replay matched all saved data and the chart reproduced byte for byte.
