# CL1661 · Matching ordinary shoulder motion still misses its abrupt reversals

[Protocol](PROTOCOL.md) · [Dynamics](../../scripts/continual/relaxing_shoulder.py) · [Scoring](../../scripts/continual/relaxing_shoulder_score.py) · [Results](results.json.gz) · [Stress protocol](STRESS.md) · [Stress data](stress.json.gz) · [Tests](../../tests/test_relaxing_shoulder.py)

**A frictionless shoulder response cut mean incremental error from 1.127 to .929 encoder counts. It missed all six abrupt turns on the later recordings.** Among 10,113 stable responses with training loss within 25% of the best, none reproduced even one of the three turns under unchanged pitch requests. Reject this family as a replacement for the existing arm stress. Keep the frictionless fit as a comparison for ordinary motion.

## Reissue the actual commands

The [CL1657 bound](../cl1657_peer_motion/README.md) exposed missing recoil on two early lifts. Fit a model with velocity, delayed input and a restoring force toward a moving average of the past shoulder angle. The extra force can pull the shoulder back before the target is reached. In counts per 30 Hz interval, let q be position, v velocity, a the moving average and u the delayed target, linearly interpolated across reads.

```text
free   = retention × v + drive × (gain × u − q) + spring × (a − q)
v_next = sign(free) × max(0, |free| − friction)
a_next = a + relax × (q − a)
q_next = q + v_next
```

Start at relative zero with no previous velocity or pending commands. Use the [public Desk 65 pitch records](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). Fit to all 198 intervals in activations 41–50 before replaying 51–58 with fixed coefficients. Quantize the actual requests to whole counts. Simulate only the shoulder from prior commands, round the resulting position at each read and score the signed increments. Use [CL1271](../cl1271_response_shape/README.md) original shoulder at nominal times as the comparator. A held interval means all three pitch commands repeated at its start. No camera or action change.

| Model | Training loss | Position MAE | Increment MAE | Held increment | First activation | First five per activation | Final travel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | — | 2.812 | 1.127 | .986 | 1.250 | .975 | 28 |
| Full | 23.27 | 2.766 | 1.086 | 1.014 | 1.179 | .825 | 28 |
| Refit without spring | 23.67 | 2.883 | 1.137 | 1.014 | 1.250 | .900 | 30 |
| Refit without friction | 22.00 | 2.756 | .929 | .833 | .964 | .675 | 31 |

Errors are absolute counts averaged over observations. The later recordings contain 197 intervals including 72 held. One count is .0879°. The loss averages squared position error plus four times squared increment error before quantization. Each refit used the same budget of 5,120 candidates and sampling seed. The full family includes the frictionless solution but its search stopped at a worse fit. The results do not identify friction or other hardware properties.

The frictionless fit reduced total increment error on seven activations and tied on 53. Excluding its largest gain still saved 30 counts of absolute error. On held intervals it gained on five, tied two and lost on 58. Its parameters in [code order](../../scripts/continual/relaxing_shoulder.py) were approximately 2.768 intervals of delay, .832 retained velocity, .212 drive, .867 gain, .292 spring, .321 relaxation and zero friction. Exact parameters and trajectories are in [results](results.json.gz).

## Reversal and settling failures

Require at least two counts each way on consecutive intervals. None of the four rows above generated any abrupt turn, even shifting the quantizer by ±.49 count. A one-read timing tolerance therefore recovered none. Two-read displacements about the three known held centers show where the response diverged.

| Activation / center | Recorded | Full | Without friction |
|---|---|---|---|
| 51 / 8 | −11 → +3 | −4 → −2 | −5 → 0 |
| 52 / 8 | −10 → +3 | −5 → −2 | −5 → −1 |
| 56 / 23 | −4 → +3 | +1 → +1 | 0 → +1 |

Across the ten full refits each omitting one earlier activation, no turn matched. One extra occurred after omitting 48. Reconstructing the internal average from measured history and replacing the position and velocity at every read did not recover a turn for any of the three main fits. In this one-step diagnostic the full model gave one false call and the frictionless model none. Omitting 43 recovered 51 read 8 under these measurement resets, with one false call.

Final travel sums absolute increments beginning at the last changed pitch request until the end of observations. On 55 that request came at the last read and there was no following interval. Across the eight recordings, measured final travel totaled 45 counts. On quiet 51 the frictionless replay predicted three vs one recorded. On 56 it predicted three vs 13, worse than the original five. These partial holds cannot establish safe settling.

## Does a stronger recoil lie within the fitted range?

[Supplemental survey](../../scripts/continual/relaxing_shoulder_stress.py) after the first result. Combine the fitted frictionless response with 131,072 scrambled Sobol samples of the same six remaining parameter ranges. Reject 649 with spectral radius ≥1. The best training loss remained 22.00. Within each budget select the response with largest positive one-interval return on a sustained −14 count step, the median peak absolute request on 41–50. Selection used the first 15 intervals of that probe. The stress deliberately favors strong motion on this synthetic input.

| Training loss budget | Candidates | Probe rebound | Later increment MAE | Held MAE | Exact turns / extra | Held exact / extra |
|---|---:|---:|---:|---:|---:|---:|
| Minimum | 1 | .54 | .929 | .833 | 0 / 0 | 0 / 0 |
| Within 25% | 10,113 | 2.91 | 1.223 | 1.111 | 0 / 1 | 0 / 0 |
| Up to twice minimum | 67,751 | 6.38 | 1.340 | 1.194 | 1 / 8 | 0 / 0 |
| All stable | 130,424 | 17.89 | 8.574 | 7.431 | 1 / 30 | 1 / 17 |

In hindsight, among all candidates up to twice minimum loss, one matched 51, a different one matched 52 and none matched late 56. Only 45 of the entire stable set matched both early events. Each produced at least four extra abrupt turns. The lowest training loss among those 45 was 99.68, 4.53 times the minimum. These are coarse event matches, without requiring the correct total excursion. This sample cannot rule out every possible response.

A single stationary law with nominal timing and identical initial state leaves a large gap. Test how much the concurrent elbow movement or unobserved loading before activation can change shoulder motion under matched inputs. No physical cause, play benefit, live safety decision or new setting follows.

## Reproduction

Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1. The final fits took 1.02 Python CPU seconds, the survey 2.76 s. An initial run took 1.03 and 2.31 s. A synthetic test revealed an empty held subset warning. Returning a missing score in that case and regenerating gave identical forecasts, fits and statistics. Fifteen combined tests passed in 2.56 CPU seconds. Verify hashes before regenerating in a copy without the two output archives. Embedded CPU times vary.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check artifacts/cl1661_relaxing_shoulder/files.sha256
.venv/bin/python -m scripts.continual.relaxing_shoulder_score
.venv/bin/python -m scripts.continual.relaxing_shoulder_stress
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_peer_motion.py tests/test_relaxing_shoulder.py
```
