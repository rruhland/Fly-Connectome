# CL406 · Most of the recovery came within one movement

[Plan](PROTOCOL.md) · [Estimator and controller](../../scripts/continual/velocity_stream.py) · [Native trials](../../scripts/continual/velocity_stream_trials.py) · [Audit](../../scripts/continual/velocity_stream_score.py) · [Results](results.json) · [Tests](../../tests/test_velocity_stream.py)

Change the estimated public velocity by ±10% without altering the physical ball. A and B begin with opposite changes, switch sign, restore ordinary speed and return to the first change. Six starts per block. Public optical packets come from CL387 and the two histories use the same launch roster. Use a fixed initial optical observer without the robust player's earlier updates. Compare each pair of consecutive positions against mean reported velocity times the frame interval. Project displacement onto the reported velocity. Maintain a distribution over log scale using Gaussian noise, an outlier component and a small probability of returning to the prior each tick. No outcome or actual multiplier enters this estimate.

Use the current estimate to reread the initial packet and retrieve the CL404 small motor on every tick through ten. Change the five rates by a quarter of the accumulated difference between what the latest readout would have issued and the commands already sent. Enforce command limits. The first actual contact across the nominal comparisons was 9.25 ticks beyond the last consulted packet. Replay cannot test optical occlusion caused by changing the arm. A separate live test is needed.

| Legal / stable | Changed A | Changed B | Ordinary A | Ordinary B |
|---|---:|---:|---:|---:|
| Original signal supplied | 46/42 | 31/28 | 9/8 | 12/10 |
| Uncorrected | 20/9 | 12/5 | 9/8 | 12/10 |
| Carry over offers | 45/38 | 29/26 | 9/8 | 10/9 |
| Reset each offer | 42/37 | 29/27 | 9/8 | 11/8 |
| Prior offers alone | 43/40 | 27/24 | 7/7 | 9/7 |
| Latest interval only | 42/36 | 29/22 | 8/7 | 10/8 |
| Carry without catching up | 44/39 | 29/26 | 9/8 | 11/9 |

Both criteria passed. On changed A and B the carry model saved 26 and 18 versus uncorrected, displacing one each. Against reset it saved three and zero, displaced none on changed offers and lost one net on ordinary. Pooled legal 93 vs 91 reset and 86 prior alone. The latest interval matched reset on changed legal counts. No clear benefit from the catch-up term. Across the first offers of all four blocks on both histories, prior alone failed all eight. Carry and reset each won six. Latest won all eight. Average absolute speed error for reset was 10% at the first packet, 2.87% and 3.44% at the second and below 1% on each by the sixth. This is fast adaptation to a specific sensor inconsistency. It does not establish general visual transfer or durable skill accumulation.

Related [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) and its [implementation](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py#L219-L266) condition on an earlier action prefix with a vector-Jacobian product. Here only the sum of previously sent commands is needed. No gradients or flow model.

Run `python -m scripts.continual.native_batch velocity_stream_trials 0 1 2 3` and `python -m scripts.continual.velocity_stream_score` under CL161 settings. 2,187 branches, 86.03 worker CPU seconds, 37.22 seconds elapsed. The joint timings in the study cover all seven arms and all 46 commands together. Measure deadlines separately in play.
