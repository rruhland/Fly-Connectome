# CL1330 · Joint-specific feedback improved single returns in all four rooms

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/energy_play.cjs) · [Sessions](../../scripts/continual/energy_play.py) · [Verification](../../scripts/continual/energy_play_score.py) · [Results](results.json)

**The updating motor retained all 12 previous powered returns and gained five.** It gained at least one in each new development room. Three gains came on the weaker .54 surface. The best player used the response available at the first opening throughout each session. This supports using learned body knowledge. Further updating of this input cost one return in these rooms.

Use the [CL1329 shared readout](../cl1329_joint_energy/README.md) at each exchange through half an interval beyond the estimated second impact. The earlier player uses a different pitch policy and timing. To isolate the contribution of body memory, keep the new readout and pool the joints' first three response coefficients after summing them per joint, or keep the original joint-specific estimates fixed after the first activation. No future samples enter the estimates. All players retain visual grip preparation and the underlying adaptive joint feedback after the opening. Each starts with a camera framing adjustment and calibration movements. No privileged impact state enters control.

| 32 offers | CL1296 | Pooled | Initial response | Updating |
|---|---:|---:|---:|---:|
| Powered second contacts | 12 | 15 | 18 | 17 |
| On 16 weaker offers | 0 | 0 | 4 | 3 |
| First of each room | 2 | 2 | 3 | 3 |
| Second of each room | 2 | 2 | 2 | 2 |
| Rebound switches | 4 | 4 | 5 | 5 |
| Final two restored offers | 3 | 4 | 4 | 4 |
| Returns per room | 4, 1, 5, 2 | 5, 2, 5, 3 | 6, 2, 7, 3 | 6, 2, 6, 3 |
| Missed activations | 0 | 0 | 1 | 1 |
| Median run | 0 | 0 | 1 | 1 |

**No powered pairs.** Count powered contacts only after the first, requiring upward paddle speed above 50 mm/s and subsequent rise ≥45 mm. All 16 held controls stayed inactive. No sustained warnings. The new updating and initial players missed activation 133013. The independent check never verified release even though the earlier gate allowed it. CL1296 activated but also scored zero on that offer. Keep that check. Edge exits rose from nine to 15. On 21.77 matched seconds versus CL1296, median jerk per speed fell from 692 to 557/s² while speed rose from 15.08 to 17.96 and rapid reversals rose from 2.25 to 2.57/s. Keep as an energy candidate. No claim of smoother motion.

On the weaker surface, median rise including a zero for absent second contacts went from 32.8 to 38.0 mm with updates. Earlier optical estimates and motion vary by history. Six of eight public Desk 65 flights had a visual match on interval, drift and rise vs four before. Median observed interval 224 ms in both real and updating simulations, but shift +.93 vs +2.41 real held radii. Enlarged early marks appeared on 15/32 vs 7/8 real. No hardware claim. [CL1331](../cl1331_startup_body/README.md) tests what happens if this motor lacks calibration readings.

Run four batches of `python -m scripts.continual.native_batch energy_play 0 1 2 3` using slots 0–3, 4–7, 8–11 and 12–15. Run `python -m scripts.continual.energy_play_score` to combine the checked histories. To repeat the per-player audits run that command first with each of `online`, `original`, `frozen`, `pooled` as the final argument. Generation 712.44 CPU s, verification 241.19 excluding external processes.
