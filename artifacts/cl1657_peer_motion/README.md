# CL1657 · Why delay alone misses two recorded shoulder turns

[Protocol](PROTOCOL.md) · [Forecaster](../../scripts/continual/peer_motion.py) · [Scoring](../../scripts/continual/peer_motion_score.py) · [Results](results.json.gz) · [Supplement](BOUND.md) · [Bounds](bounds.json.gz) · [Tests](../../tests/test_peer_motion.py)

**On Desk 65 activations 51 and 52, the shoulder moved back three counts after at most one count of positive target change.** Adjusting the delay cannot reproduce that much motion within a broad family of independent shoulder models. Both failures matter for the simulated arm, which must handle motion after the commands level out. The new online prediction still missed all three abrupt turns under unchanged pitch commands.

![Shoulder movement at the two early turns, measured and simulated](shoulder.svg)

The [plot](../../scripts/continual/peer_motion_plot.py) uses the public [Desk 65 readings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). Targets are relative to their initial reference and measurements to their initial read. No absolute tracking error follows. Shading marks the two intervals after the extremum. The replay uses CL1271's changed-elbow response at recorded read and completion times. Read numbering starts at zero. At read 8 all three pitch requests repeated the preceding targets. The next request changed on 52. The logged kinematic lift fell .91 and .94 mm respectively across the shaded intervals.

## Which joint motion the replay missed

Replay each recorded pitch request with two [CL1271](../cl1271_response_shape/README.md) responses at nominal 30 Hz and at recorded times. For every incoming step of at least two counts on 51–58, check the same axis, direction and whether the other two pitch encoders were moving together with it, opposed, newly quiet or already quiet. See [definitions](PROTOCOL.md). A match requires the same class and a material step in the recorded direction. Counts below are matches per recorded opportunity.

| Replay | Together / 120 | Opposed / 6 | Newly quiet / 22 | Quiet / 33 | Abrupt turns matched / 6 | Extra turns |
|---|---:|---:|---:|---:|---:|---:|
| Original nominal | 105 | 0 | 2 | 6 | 0 | 0 |
| Changed elbow nominal | 105 | 0 | 0 | 6 | 0 | 1 |
| Original recorded timing | 106 | 0 | 1 | 11 | 0 | 1 |
| Changed elbow recorded timing | 106 | 0 | 1 | 11 | 0 | 1 |

The last replay matched the incoming joint direction and threshold at 141/181 opportunities, including 2/6 just before turns. Three of the six turns followed an opposing peer. Two followed peers becoming quiet. Mean absolute error in next displacement projected at the local Ready tangent was 1.05 mm overall, .90 mm with both peers quiet or newly quiet, and 1.41 mm on turns. An interval with two eligible joints contributes twice. These are encoder projections, with no independent observation of the blade.

## A bound independent of the fitted clock

After seeing the above mismatch, [test](../../scripts/continual/peer_motion_bound.py) any fixed mixture of delayed shoulder targets with constant offset and no residual response from before activation. Give each window its own weights and delays. Allow even separate time warps for each component as long as each follows the commands in order and never reads ahead. If the positive return of any component is at most **A**, its drop at most **B**, the net gain at most **g**, and the sum of absolute negative weights **m**, then the return cannot exceed **gA + m(A+B)**. A nonnegative smoothing kernel has m = 0.

On 51 the shoulder dropped 11 counts from read 6 to 8, on 52 it dropped 10. Both returned three counts by read 10, requiring at least two after allowing one count of displacement error for nearest-count rounding. Both had A = 1. B was 19 and 20. For unit gain, this requires m ≥ 1/20 and 1/21 respectively. Even at gain 1.25, the lower bounds are .0375 and .0357. The normalized CL1271 shoulder step has only .0274 total downward variation in its gain.

| Two reads each way | 51 | 52 |
|---|---:|---:|
| Order alone, gain ≤1 | .0500 | .0476 |
| Fixed delays, gain ≤1 | .1148 | .1061 |
| Fixed delays, gain ≤1.25 | .0500 | .0682 |
| Fixed delays, gain ≤1, two counts displacement error | .0328 | .0303 |

For fixed delays enumerate every distinct command triple at the logged read times by sweeping the differences between reads and acknowledgments. Bound the downward approach and upward departure jointly using 101 convex combinations of their signed sizes. For every combination the same inequality applies to the maximum and minimum over the triples. Report the strongest lower bound. A zero bound gives no fit guarantee.

With unit gain and one count of error, order alone gave a positive two-read bound on 2/6 abrupt turns and 0/25 other complete negative approaches in 51–58. Fixed delays gave 3/6 and 2/25. In 41–50, order alone found one more conflict at 47 read 7, outside the abrupt turns. The conflicts on 51 and 52 go away with two counts of displacement error under order alone, or on one-read windows under order alone. Late 56 has no positive bound. Initial movement, changing gain, cross-axis response, sensing error or dynamics internal to the servo could defeat these assumptions. The bound does not identify a physical cause.

## Did online calibration help?

On every material approach predict an immediate opposite step of at least two counts. Reweight [CL1406](../cl1406_servo_distribution/README.md) reversal odds by the ratio of past peer-phase frequencies on turns vs nonturns. Update from completed intervals, starting with 41–50. All versions use the same continuously updating CL1406. The controls vary only the extra counts and inputs. Replay reproduced all 181 earlier baseline forecasts to 1e−10.

| Phase evidence | All Brier | Held Brier / 46 | Average precision | True / false calls | First activation Brier |
|---|---:|---:|---:|---:|---:|
| None | .02094 | .05972 | .496 | 2 / 0 | .02752 |
| Carry | .01924 | .05684 | .623 | 3 / 1 | .02050 |
| One read late | .02316 | .06203 | .473 | 2 / 1 | .03217 |
| Command steps | .02138 | .06007 | .480 | 2 / 0 | .03054 |
| Frozen after 50 | .01816 | .05499 | .640 | 3 / 1 | .02114 |
| Start on 51 | .01838 | .05232 | .725 | 3 / 1 | .01501 |
| Clear each activation | .01794 | .04706 | .628 | 2 / 0 | .01501 |

Lower Brier is better. At .5, carry retained both calls, added a correct and an incorrect one on 56 reads 7 and 14. The false alarm preceded +1. For the three held turns, risks changed from .116, .044, .027 to .233, .160, .016. Held average precision fell .283 to .261. Removing 51 or 52 from scoring reversed the small held Brier benefit. Clearing only phase evidence beat carrying it on held Brier under every omission. The first five intervals in each activation gave 34 eligible approaches, no events and zero forecast risk throughout.

On [CL1652](../cl1652_gap_transfer/README.md) carry histories, begin independently per installation with the first offer as practice. Grade the remaining 24 offers including four held controls and two missed starts with no active intervals. Of 721 material approaches, 19/600 with same-direction peers reversed vs 0/120 in Desk. Carry raised overall Brier from .00834 to .01026, worse on all four installations. Calls rose from 22 correct and three false to 23 and eight with none displaced. On 48 held approaches it caught both turns vs one, but delaying the phase gave better Brier (.00478 vs .00813). Different commands and actor confound the comparison. These are previously inspected histories. No offer was replayed under changed control.

**Reject the added predictor.** Future arm simulations should check the full sequence from fast negative approach through the subsequent positive displacement on 51 and 52 while retaining quiet controls. A mean improvement across coordinated movements can leave those transitions absent. No change to hardware, motor policy or stopping decisions follows.

## Reproduce

From the repository root with the public Git object available, verify the files first. Regenerate in a copy without the two compressed outputs or SVG. CPU was 3.53 s for replay, .23 s for the bound, .14 s for drawing excluding imports, and 1.07 s for eight passing tests. Timings vary.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check artifacts/cl1657_peer_motion/files.sha256
.venv/bin/python -m scripts.continual.peer_motion_score
.venv/bin/python -m scripts.continual.peer_motion_bound
.venv/bin/python -m scripts.continual.peer_motion_plot
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_peer_motion.py
```
