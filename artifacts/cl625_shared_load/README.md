# CL625 · A shared movement change ties its opposite

[Protocol](PROTOCOL.md) · [Native practice](../../scripts/continual/shared_load.py) · [Holdout checks](../../scripts/continual/shared_load_score.py) · [Results](results.json) · [Tests](../../tests/test_shared_load.py)

Independent reviewer own_half identified two different ways the arm lost a return on its own half. Of nine such [CL510](../cl510_rolling_cuts/README.md) practice losses, four struck the net, including all three opening faults. Five had larger radial offsets and never reached the net. On 5586, a different historical return succeeded with less forward speed and more upward velocity. The reviewer suggested constraining a common correction with earlier wins. Primary designed, implemented and verified this experiment.

The selected public cue identifies 14 slow central arrivals including four net faults and eight wins. It was chosen retrospectively. The first four writes stay fixed. Each subsequent five-joint command receives a change equal to its magnitude times a shared five-vector, followed by clipping. Evaluate the original and 37 pairs of opposite vectors at five heights per attempt, totaling 5,250 native trials. Practice scores combine fraction of legal outcomes and a bonus for all five heights. Proposals losing any earlier nominal win are ineligible. Predict each attempt's correction from all other launches, with and without public forecast similarity weights.

| Readout | Legal / 14 | All five | Net saves | Opening saves | Displaced |
|---|---:|---:|---:|---:|---:|
| Earlier player | 8 | 8 | 0 | 0 | 0 |
| Shared winner | 10 | 8 | 2 | 1 | 0 |
| Weighted by forecast | 10 | 8 | 2 | 1 | 0 |
| Shuffle weights | 10 | 8 | 2 | 1 | 0 |
| Reverse either winner | 10 | 8 | 2 | 1 | 0 |

**Stop.** The shared rule saved 10556 and 8413, but neither lasted across all heights. Reversing the learned correction tied it. Even knowing the outcomes beforehand, only three net losses could be rescued at the original height and two by a single action across all heights per case. On 10556, 47 actions won at the original height, only one across all five. On 5586, none worked. Selection cannot explain a gain over competing directions. No widening or live deployment.

The first verification expected the simulator to return exactly 46 rates. The native engine pads to 72 and may stop on a terminal event. After checking the padding, a second run exposed a shorter record on 4491. Repeated all slots with equality through the active prefix and a zero suffix check. The three previously completed slots reproduced their recorded results. Limits and proposals stayed fixed. Final worker and score CPU time 187.15 seconds, excluding aborted runs.

Use CL510 settings. Run `python -m scripts.continual.native_batch shared_load 0 1 2 3` then `python -m scripts.continual.shared_load_score`.
