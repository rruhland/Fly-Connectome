# CL419 · The arm learned some steering from observed effects

[Plan](PROTOCOL.md) · [Policy](../../scripts/continual/ball_request.py) · [Native trials](../../scripts/continual/ball_request_trials.py) · [Reissue and scoring](../../scripts/continual/ball_request_score.py) · [Results](results.json) · [Tests](../../tests/test_ball_request.py)

Using the same public detector as CL369, read the departing ball on all 38 successful demonstrations and 20 contacted faults. For each example store the incoming forecast, commands and an estimated lateral position after .60 seconds. This approximation extrapolates lateral speed from the forecast contact coordinate. The player gets a requested half on each test arrival. Retrieve 32 nearby demonstrations, align by time to arrival and read the five joint rates for each interval with the CL404 local linear fit. Issue absolute references on the CL416 4096-step grid. There are no joint targets or expert motion queries in the readout. The data still come from an assisted player and the incoming estimate uses the existing optical forecast. The camera detector uses body geometry, calibration and a window based on the practice player's clock.

Test both directions from each of 136 native states on distinct launch IDs from practice. First panel uses 81 CL387 opportunities and second uses 55 CL410 opportunities. Both use regular physics. The 272 requests are paired and later offers within games are correlated. Each count of correct placements requires a legal return. Two-way counts arrivals with both requests correct, out of 136. Stability requires legal credit at the original and both ±1 mm heights regardless of direction. Gains and losses count correct placements against ignoring the goal for the 136 original directions alone.

| Memory | Correct first / second | Legal | Stable | Two-way | Gains / losses |
|---|---:|---:|---:|---:|---:|
| Observed effects including faults | 51 / 47 | 147 | 108 | 21 | 16 / 6 |
| Ignore goal | 43 / 28 | 142 | 118 | 0 | 0 / 0 |
| Shuffled effects | 38 / 25 | 130 | 101 | 4 | 5 / 14 |
| Observed effects, wins only | 58 / 47 | 158 | 130 | 19 | 17 / 4 |
| Demonstrator's intention on readable set | 53 / 45 | 133 | 110 | 30 | 15 / 7 |
| Demonstrator's intention on all 70 | 60 / 49 | 136 | 111 | 36 | 21 / 6 |

**Stop the lateral proxy.** The effect labels let the arm choose a direction on some later arrivals. Correct placements increased from 71 ignoring the goal and 63 shuffling labels to 98 with observed effects. Omitting the 20 faults reached 105 with 22 more stable legal shots. The lateral label alone can treat a motion that fails to clear the net as an example of achieving a requested goal. This is one possible explanation. Differences in coverage and the size of the retrieval neighborhood relative to memory also matter. Intention already agreed in sign with the measured effect on 49 of 58 examples. There is no evidence here of improving on the demonstrator's instructions or learning continually. No complete games.

Recomputed all training rows, forecasts and commands. Verified identical output when ignoring the request. Whole 46-cycle readout including quantization across all conditions took 1.45 ms median and 6.86 ms p99. Two of 1,632 calls exceeded 16.67 ms, including one observed-effect call at 21.80 ms. Maximum overall 88.59 ms. Parallel development timing excludes vision and forecasting. The test uses an open-loop sequence per request, so these timings do not establish live readiness.

With CL161 settings run `python -m scripts.continual.native_batch ball_request_trials 0 1 2 3`, then `python -m scripts.continual.ball_request_score`. The 3,046 native branches used 103.01 worker CPU seconds in 45.88 seconds elapsed. The trial files include public training histories in processed form, issued commands and measured outcomes.
