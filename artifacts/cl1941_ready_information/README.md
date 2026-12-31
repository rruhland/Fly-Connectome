# CL1941 · What the arm could learn before the first request

**An informative simulated Ready movement helped on the early response.** It changed 34 of 48 first commands and gained 19 first-five tracking successes over erasing the same preparation, with none displaced. A simple fixed positive movement gained the same 19. On the delayed response even hindsight could not produce a single success under a relaxed version of the movement limits. Across all three responses the tracking advantage was 5.3%, below the 10% screen, and the full-movement error rose. Keep this as an offline information test. No real arm actions, instructions for device settings, or deployment recommendation.

![Response classification during preparation and tracking error with a relaxed bound](calibration.png)

[Protocol](PROTOCOL.md) · [motion screening](ELIGIBILITY.md) · [forecast definition](FORECAST.md) · [motor](../../scripts/continual/ready_information.py) · [scores](summary.json) · [full trajectories](trial.json.gz) · [authority audit](audit.json)

## How the information became available

Every recorded pitch axis on [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) started negative. [CL1939](../cl1939_directional_response/README.md) fit separate responses for positive and negative writes while tying the plateau. Before the first negative increment of a movement, a positive command could respond a half read earlier, in the nominal way, or one read later. We checked that those variants agree exactly on the 395 measured intervals in all 18 recordings. The data do not establish any of these unobserved responses.

This simulation models a return to the opening regime after a settled break of 12 quiet intervals. At most 11 quiet intervals preceded an internal positive change in the recordings. All moving preparations were closed excursions with a six-count peak per axis (.527°), travel 12 counts per axis, equal peak rate and sum of squared rates. All elapsed times were 24 reads (.8 s). The models settled exactly before the active request. A physical arm can retain slack, flex or other effects after a quiet period. No such reset is assumed for hardware.

We evaluated 288 candidate movements using simulated encoder likelihoods with random quantizer phase and .12-count noise. Practice scored probability error and movement cost. The selected positive excursion had one plateau read. The smoother positive comparison had two. A sign reversal of the selected movement leaves the three hypotheses indistinguishable because the first change was already negative. The learner updates its weights on each joint by comparing the observed encoder response with the predictions. It uses no setup label.

| Correct response class across all held joints | After two reads | After five | At end of preparation |
|---|---:|---:|---:|
| Selected | 59.8% | 74.8% | 81.5% |
| Fixed positive, same effort | 47.0% | 70.1% | 75.5% |
| Still or reversed | 33.3% | 33.3% | 33.3% |

The selected movement recognized the delayed case most often, 97.6%, versus 79.2% nominal and 67.7% early. It mainly improved the nominal classification compared with the fixed positive movement.

## What reached the motor

Use a causal filter on four recent positive opening rates and the previous position discrepancy. The weights are shared across all joints and both tasks. Contributions from early and delayed corrections are weighted by the corresponding online probabilities. Commands remain discrete with CL1867's travel, speed, braking, energy and direction limits. An evaluator-only control supplied the correct response.

A single [480-proposal fit](practice.json) used 48 prior CL1936 table movement excerpts with known response hypotheses during simulated practice. The lowest-loss proposal increased command jerk per speed by .094. [Eight of the existing proposals](eligible.json) passed both movement screens. Before opening held results we chose the lowest loss among those eight. The practice improvement was small, .11160 to .11088 count early, with total weighted cost slightly worse than raw. No subsequent fit. The motor readout had no bounce requests in practice. The sensor priors used Desk recordings, so this is not acquisition from table experience alone.

Evaluate 48 other CL1930 table windows and 48 CL1916 rehearsal bounce excerpts on newly initialized arms. All 48 table requests and **23 distinct bounded bounce requests** were absent from practice. There are two closely related films per one of 24 bounce releases. No independent-trial interpretation. In every test the actor receives the current requested rate, earlier commands and encoder observations. Success here means mean absolute tracking error at most **one count over five reads** of the three pitch joints, relative to applying the original commands on the nominal signed model. Continuous responses score movement. Quantized receipts drive learning. No responsive camera, actual ball or game score.

| Bounce, 48 per response | Early | Nominal | Delayed | Mean first five | Mean through hold | Early successes / 144 |
|---|---:|---:|---:|---:|---:|---:|
| Raw requests | 1.008 | .000 | 2.962 | 1.323 | .377 | 66 |
| Selected, online | .684 | .078 | 2.962 | 1.241 | .542 | 96 |
| Fixed positive, online | .598 | .194 | 2.962 | 1.251 | .584 | 96 |
| Erase preparation, then online | .968 | .002 | 2.962 | 1.311 | .478 | 77 |
| Freeze after selected preparation | .681 | .078 | 2.962 | 1.240 | .554 | 96 |
| Accurate timing supplied | .283 | .000 | 2.962 | 1.082 | .519 | 96 |

Erasing, waiting and sign reversal produced identical active commands. Early gain over erasing was at least .067 count after omitting any paired release, and .006 over the fixed positive movement. The extra read-by-read updating after calibration improved first-five one-step position forecasts (.304 to .162) but freezing gave essentially the same tracking score. On 48 other table requests even the informed readout issued unchanged commands. Early position forecast MAE fell .053 to .020 vs still on table and .340 to .162 on bounce.

**Why the delay was hard.** The [evaluator](../../scripts/continual/ready_information_audit.py) enumerated admissible first-five integer sequences for each pitch joint separately, giving it the exact goal, future request signs and exact arm. Removing the shared energy constraint enlarged the reachable set. Even the resulting optimistic mean error bound was 2.903 on delayed bounce vs 2.962 raw. Zero of 48 could reach the threshold. The first rates often already saturated acceleration and speed. For the early response the bound was .110. Here braking had room to help. Recovery suffered. In this case the selected motor improved early error but raised mean 16-read active error from .536 raw to .893 and hold error from zero to .403.

## Costs and broken assumptions

- Active and hold motion on the three matched laws had no rapid turns for either raw or calibrated bounce. Command jerk per speed fell 499 to 491, measured 349 to 337 at speeds within 1%. Mean maximum-axis hold travel fell 19.801 to 19.726 counts. Including preparation, rapid command turns rose zero to six and measured rapid turns remained zero. The selected preparation alone had higher normalized jerk than the equal-effort fixed movement, issued 728 vs 556 and measured 548 vs 428. Every probe adds motion and the duration is an explicit cost.
- On 48 independent intermediate timing vectors with ±5% gain variation, early error was 1.073 vs 1.112 still and 1.080 fixed. One extra success and four lost vs fixed. With the response inverted between calibration and use, the selected preparation displaced 11 successes and gained none vs erasing across 96 comparisons. The arm identified the new class on 96% of axes after five receipts, too late to recover the opening.
- These are controlled hypotheses with known command timing, finite settling and modeled sensor noise. This cannot demonstrate physical calibration or safe movement. Before more calibration search, test whether earlier public evidence gives enough time for a delayed arm to begin moving and recover, while protecting the previous wins.

## Reproduction

At repository root, leave out output flags to replay and compare. The 21 targeted tests include independent reconstruction of all continuous trajectories and quantized receipts with the earlier interpolation basis. A first test compared reversed posterior sums exactly and detected machine-precision summation order differences. The final check uses absolute tolerance 1e−15. No experiment changed.

All five stages reproduced the saved outputs. About 107.33 CPU seconds including 41.27 for acquisition, evaluation, audit and plotting, 29.21 for both test passes and 36.85 for full reproduction, excluding exploratory checks.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c artifacts/cl1941_ready_information/files.sha256
for part in fit screen trial audit chart
do
  taskset -c 1 .venv/bin/python -B -m "scripts.continual.ready_information_$part"
done
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_ready_information.py tests/test_motor_expression.py
```
