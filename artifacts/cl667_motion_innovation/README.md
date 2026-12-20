# CL667 · New visual evidence changed motion and helped all four stress drops

[Protocol](PROTOCOL.md) · [Online method](../../scripts/continual/motion_innovation.py) · [Reissue](../../scripts/continual/motion_innovation_score.py) · [Results](results.json) · [Tests](../../tests/test_motion_frame.py) · [Replication](../cl669_context_flight/README.md)

The learner starts with two active table games and no drops. Keep the shared joint inverse adapting in every moving condition. The incoming prior is learned only from raw table images in [CL666](../cl666_motion_frame/README.md). Start learning a local vertical correction at the third paired position. Subtract a line fitted to earlier positions from the newest height. Divide that difference by the same operation applied to a unit quadratic. Subtract the predicted curvature, then weight by measurement uncertainty and reduce the influence of unusually large errors. Carry one scalar estimate across flights in the drop. Contrasts are orthogonal within a growing window under independent equal noise. Consecutive sliding windows overlap and estimated precision can be optimistic.

Use [CL665](../cl665_visible_gap/README.md) delivery, static alignment and the signed table response without supplying a bounce height or a lateral target. Each release also changes the simulated payload, drag and actuator gain. The experimenter changes gravity by ±22%, deliberately beyond expected Earth variation. The actor sees public observations only. Cold optics starts with zero predicted curvature and higher uncertainty. Reverse flips each residual before learning. Static optics leaves the joint learner on.

| Method | Low gravity | High gravity | Total |
|---|---|---|---:|
| Online | 7, 5 | 9, 7 | 28 |
| Static optics | 5, 3 | 8, 6 | 22 |
| Reverse | 2, 2 | 4, 5 | 13 |
| Cold optics | 8, 7 | 3, 8 | 26 |
| Supplied Earth gravity | 2, 3 | 7, 8 | 20 |
| Stationary | 3, 2 | 2, 3 | 10 |

Online improved on static optics in every case, with the first changed joint request at cycles 10, 12, 10 and 10. Paired shadows on the active and static records reduced mean absolute vertical speed error from .216 to .036 m/s over eight first contacts and .219 to .019 over 47 later contacts. Both forecasts used the latest common issue preceding contact. This differs from CL666's 50 ms cutoff. Native events entered only the audit. Observed arm movement led impact by 18.75–68.75 ms. No online expiry. Even-cycle motor p99 reached 11.79 ms. All 742 online rendered cycles missed 16.67 ms.

**The prespecified transfer test failed.** Cold optics won three of four. Retain resetting updates as a comparison to isolate optical adaptation. Test whether uncertainty about earlier contexts can improve reuse. Do not infer a gain from pretraining the visual model or from updating the joint inverse here. Checked native replay, public control reissue with current encoders masked, identical observation prefixes and unchanged static curvature.

With the same private simulation profile run `python -m scripts.continual.native_batch motion_innovation 0 1 2 3` then `python -m scripts.continual.motion_innovation_score`. Primary, 230.30 CPU seconds.
