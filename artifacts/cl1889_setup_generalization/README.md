# CL1889 · Can ordinary Ready measurements identify a useful earlier flight?

**Only when the release bias followed the arm.** In four new simulated histories the spin reversed when the arm and camera changed. On 19 readable follow-ups the drift prediction error at activation was 40.0 mm/s vs 135.1 using only the current fall and 116.3 copying the latest flight. Restoring the arm restored the earlier prediction. Keeping the arm and reversing only spin broke the association. The simpler rule of copying the latest flight with a similar measured arm response nearly matched the result. **No extra powered hits.** Keep the current player.

![Activation error by condition and order](transfer.png)

## From experience to the first prediction

Six fresh A A B B A A development sequences with signed 18–28 rad/s spin, independently varying lateral velocity, height and grip. In four histories the arm response and camera mounting change at B, in two they stay put. These are different histories. Spin is deliberately correlated with the setup in the first four. It is never observed by the learner. This is a stress test of that correlation. It gives no diagnosis of the actual ball. Use the [CL1884](../cl1884_short_flight/README.md) responsive two-camera simulator, short flights, automatic Ready, practiced table and bounce controller, and online arm adaptation within each drop. Each preparation starts afresh. Only the new drift estimator retains experience across drops in each history.

At activation measure the last two readable horizontal offsets within 85 ms including available preactivation marks. Clip the incoming speed to ±150 mm/s and take 45%. Predict the additional drift using earlier completed flights. The key combines six wrist appearance features with [CL1779](../cl1779_wrist_recall/README.md) scaling and three response coefficients from the [CL1750](../cl1750_table_observer/README.md) table prior conditioned on 60 ordinary Ready reference and encoder pairs. No setup ID or future observation. Keep up to eight matching residuals in the estimate. Average over possible times of a change of the underlying bias using a Gaussian model with a 20% change probability at each lesson. No fitting or backpropagation here.

Teach only after confirming the second retained local gap minimum. Convert [CL1886](../cl1886_face_travel/README.md) relative image displacement plus estimated face movement to mm/s using the observed interval, 20 mm per held radius and assumed 40 ms frame age. This is an apparent speed. The absolute ball centers, exact exposure times and simulated physical contacts remain separate graders. No replacement for missing lessons. All 33 retained new pairs matched both physical contact times within 50 ms at exposure midpoint. Median remaining lead from first confirmation to second exposure was 119 ms on visible changes and 132 ms on hidden changes. To second physical contact it was 110 and 131 ms.

## Limits of the prediction

Mean absolute error in mm/s on later readable offers. Frozen keeps the first residual in the entire history. Pooled uses every earlier lesson without Ready matching. Latest copies the last observed speed. The last column uses only the first rising interval, **after** activation.

| Panel | Active | Pairs | Later scored | Matched | Reset | Latest | Pooled | Frozen | First rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Visible change | 24/24 | 23 | 19 | 40.0 | 135.1 | 116.3 | 119.7 | 117.6 | 39.5 |
| Concealed change | 11/12 | 10 | 8 | 180.1 | 167.4 | 186.5 | 180.1 | 135.1 | 50.6 |
| Earlier CL1884 | 22/24 | 19 | 14 | 76.0 | 65.0 | 84.7 | 69.9 | 80.2 | 35.2 |
| Desk 65 | 8 logged | 7 | 6 | 46.6 | 188.1 | 41.0 | 46.6 | 42.6 | 56.1 |

Visible-change error by offer **165.9 / 29.3 / 138.3 / 18.9 / 10.7 / 27.3**. The switch has no corresponding lesson. Restoration error using latest was 235.7. Ten of the 19 later shifts were negative. Matched got 16 signs, improved 15 and worsened zero vs reset, improved 15 and worsened four vs latest. The smallest lead against any of the four required controls after omitting any one history was 67.7 mm/s. Independent ball-image error was 39.3 vs 125.7 reset. Reversing memory gave 245.4 on the primary measure, retrieving mismatched observations 230.7, wrist alone 86.5, body alone 40.0, constant bias per matching context 40.4 and dropping descent speed 39.3. The more complex update and wrist key showed little added value here.

Concealed switch and restoration errors rose to 328.0 and 318.3, each with only two observations. Combining the activation forecast with the first observed rise reduced later error to 26.4 on visible changes but gave 115.1 on concealed changes and 48.5 on CL1884. The first rise shares samples with the optical outcome. It has much less time to influence movement.

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) is a single historical arm using a different player. The public optical and encoder rows 51–58 lack Ready features, so all share one history. Activation 52 lacks a retained pair. All seven measured drifts were positive. At assumed ages 10 / 40 / 70 ms, later memory errors were 49.5 / 46.6 / 42.1 vs latest 45.0 / 41.0 / 39.2 and fixed +175 mm/s 43.6 / 39.5 / 35.7. A constant chosen after seeing earlier Desk studies is only a development control.

## Effect on joint movement

Reissue each new drop with the same camera history, prior lessons and expiry under all alternatives. At activation project position 220 ms ahead and scale the [CL1881](../cl1881_depth_practice/README.md) direct pitch-rate addition continuously by tanh of the projection divided by 40 mm. Its phase runs over seven reads. Preserve online arm response updates and verify all original commands, motion, contacts and scores. The replay cannot establish closed-loop improvement after the first changed write. Two no-release controls remained inactive in generation. Drop 188932 never activated. All 36 drops count.

| Response | Powers 45 / 50 mm | Timing minima | Rapid issued / sensed | Speed issued / sensed °/s | Jerk per speed issued / sensed | 500 ms tail ° |
|---|---:|---:|---:|---:|---:|---:|
| Original | 13 / 7 | 9 / 6 | 10 / 8 | 26.99 / 20.48 | 502 / 431 | .132 |
| Matched | 13 / 8 | 9 / 6 | 10 / 9 | 26.81 / 20.46 | 505 / 432 | .136 |
| Reset | 13 / 7 | 9 / 6 | 8 / 8 | 26.89 / 20.44 | 502 / 433 | .133 |
| Latest | 13 / 8 | 9 / 6 | 11 / 9 | 26.82 / 20.48 | 506 / 434 | .135 |
| Frozen | 13 / 8 | 10 / 6 | 11 / 8 | 26.75 / 20.45 | 502 / 431 | .130 |

All medians zero. No pairs or longer runs. Matched changed 31 command histories and both a write and a measured pitch by half a count or more before second contact on 30. Removing earlier lessons, current descent speed or Ready matching altered 23 / 11 / 10 tapes, but just 1 / 1 / 0 activation writes. Removing descent speed lost the 188920 opening. Matched gained a timing floor on 188914 and lost one on 188935 across thirteen shifts. The 50 mm gain on 188914 also appeared under frozen memory.

[Post hoc audit](AUDIT.md) · [Results](audit.json). On the 19 later visible pairs, exact equality of the 60 Ready reference and encoder vectors retrieved nine earlier speeds and gave 79.7 mm/s error, using zero without a match. Copying just the latest measured speed within the response distance retrieved 15 and gave 40.6. Against first outgoing physical velocity on all 20 later activated offers, including the missing optical outcome, matched got 43.7 vs 44.7 for this simple lookup and 132.4 reset. Among 34 active offers reaching a second physical contact on both branches, the correction moved 22 closer to center and eight farther away, a mean 0.675 mm closer. The one active miss on 188928 remained outside the 76 mm edge at 80.99 → 79.52 mm.

## Reproduction

[Protocol](PROTOCOL.md) · [Public reader](../../scripts/continual/setup_generalization.py) · [Generator](../../scripts/continual/setup_generalization_panel.py) · [Grading](../../scripts/continual/setup_generalization_score.py) · [All results](results.json.gz) · [Audit](../../scripts/continual/setup_generalization_audit.py) · [Plot](../../scripts/continual/setup_generalization_plot.py) · [Tests](../../tests/test_setup_generalization.py) · [Checksums](files.sha256)

Use the [CL1725](../cl1725_preparation_effect/README.md) environment and pinned dependencies including the historical Git object. Run from the repository root in a copy without this study's generated outputs, retaining both protocols. Numeric inputs, commands and measurements are pinned in the results. CPU receipts vary. Generation 209.91 CPU seconds and scoring 60.69 by shell time, 291.55 including smoke checks, audit, plot and tests. No hardware, live launcher, standard player, limits or sealed cases.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.setup_generalization_panel
taskset -c 3 .venv/bin/python -m scripts.continual.setup_generalization_score
taskset -c 3 .venv/bin/python -m scripts.continual.setup_generalization_audit
taskset -c 3 .venv/bin/python -m scripts.continual.setup_generalization_plot
taskset -c 3 .venv/bin/python -m pytest -q tests/test_setup_generalization.py
```
