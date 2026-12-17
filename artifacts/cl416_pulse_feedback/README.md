# CL416 · A short movement taught a useful motor response

[Plan](PROTOCOL.md) · [Motor](../../scripts/continual/pulse_feedback.py) · [Execution](../../scripts/continual/pulse_trials.py) · [Audit](../../scripts/continual/pulse_score.py) · [Evidence](results.json) · [Tests](../../tests/test_pulse_feedback.py)

Use the first 18 transitions of one table approach to fit the response of joint velocity to the most recent nine reference increments. Pool across joints and constrain the coefficients to sum to one. Each joint displacement supplies one regression target. Quantize angles and reference targets at 4096 steps per turn. Enforce the rate and joint bounds after rounding.

For each horizon, compute the covariance of final position and velocity with the first action under a smooth distribution over possible commands (correlation .9 per tick). The learned response maps that distribution to its consequences. Regression gives a direct readout of the first action from the requested position, speed and recent commands. Reapply at each tick. No trajectories are searched. Coefficients are frozen before the native test. No further observations except initial public request and issued history are needed by this readout, so the test batches the commands. The CL413 goal supplier still provides assistance. This acquisition test excludes online revision on the test movements.

| Legal / also stable under ±1 mm | Ordinary A | Ordinary B | Delayed A | Delayed B | Total |
|---|---:|---:|---:|---:|---:|
| Three-tick exploration | 25/19 | 24/20 | 17/16 | 13/10 | 79/65 |
| Same requested signs shuffled | 24/21 | 21/16 | 6/4 | 5/4 | 56/45 |
| Ordinary reaching | 24/19 | 22/19 | 17/13 | 15/12 | 78/63 |
| No experience | 25/21 | 19/14 | 8/6 | 6/2 | 58/43 |
| Wrong command times | 19/15 | 22/17 | 14/11 | 15/12 | 70/55 |
| First six transitions only | 25/19 | 22/21 | 16/14 | 15/13 | 78/67 |
| CL311 fixed rule | 29/26 | 28/20 | 18/15 | 16/14 | 91/75 |
| CL311 with estimated lag | 28/26 | 21/18 | 19/18 | 16/13 | 84/75 |

**Acquisition passed. Structured practice and superiority to simple controls failed.** Sustained exploration saved 29 and displaced eight vs cold. Fourteen rescues also survived both shifts and changed a measured joint by .03 rad or more before contact, all on delayed inputs. Ordinary reaching saved 23 and lost three. Training on six transitions matched the ordinary reach total. Wrong assignment did surprisingly well on delayed launches and surpassed the learned rule in one cell. Each column uses a different CL346 practice input. Ordinary tests are 81 CL387 robust opportunities. Delayed tests use 55 CL410 opportunities with a two-cycle queue. Panel and delay therefore covary. These are fixed development opportunities, not independent streaks. Only four practice experiences per activity. Limits reduced the shuffled command energy to 10.31–10.93 vs 11.32–11.33 sustained. No strong claim about exploration quality.

Under CL161 settings run `python -m scripts.continual.native_batch pulse_trials 0 1 2 3`, then `python -m scripts.continual.pulse_score`. All 2,288 native branches including offsets took 87.68 worker CPU seconds in 39.65 s elapsed. Fitting the comparison set took 12–37 ms and generating the eight command histories took 17.73 ms median under load. These batch times do not measure one live control step. Stop this readout as a path to improving the main table score.
