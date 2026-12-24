# CL950 · Familiar actuator dynamics transferred across movements

[Protocol](PROTOCOL.md) · [Training and scoring](../../scripts/continual/borrowed_motion.py) · [Simulator](../../scripts/continual/borrowed_motion.cjs) · [Results](results.json) · [Receipts](predictions.json.gz)

A response learned by executing scaled table commands helped predict different bouncing commands on the same simulated joint system. **Shuffling the table movements worked at least as well in the matched comparison.** This supports transfer of motor experience. It gives no evidence that the learned response depends on table tennis.

| Prior | Response curve | Limited drive | Unseen added delay |
|---|---:|---:|---:|
| No predicted difference | 20.24 | 29.02 | 17.95 |
| Generic | 20.33 | 35.14 | 22.72 |
| Local leveling | 17.84 | 29.51 | 17.81 |
| Other family and leveling | 16.10 | 26.44 | 14.74 |
| Same family and leveling | 13.29 | 19.89 | 15.29 |
| Shuffled practice and leveling | 12.20 | 18.83 | 15.73 |
| Direct single fit, given source | 10.34 | 12.97 | 16.13 |
| Pool four fits and level | 14.00 | 23.86 | 13.99 |
| Select from four fits by leveling | 10.53 | 12.19 | 13.89 |

Mean absolute error in projected change of vertical velocity in mm/s, as in [CL949](../cl949_movement_difference/README.md). The direct, same, other and shuffled comparisons deliberately choose the practice body. The selected library uses only public leveling evidence. Selection passed its 10% threshold on both familiar families. On the new delay it barely beat pooling. Here the same-family condition uses the original curve without the added delay. A matched or shuffled fit receives half the prior mass alongside generic. The direct fit uses neither shrinkage towards a second generic prior nor new leveling.

Take the first point of 24 CL651 games. Sum both applied 60 Hz changes using [CL951](../cl951_table_receipts/README.md)'s corrected indices. An initial development run inherited the old indexing error and was discarded. Take 30 intervals starting at the first movement, zero padding if needed. Scale by CL819's ratio and enforce per-step and absolute limits. Permute increments and reapply the bounds for the shuffled control. Reissue those references in simulation. These are new training receipts on each body, not the native table game's original encoders. Each of the two training families has two joint response orderings. A four-fit library uses one game across all four bodies. Leveling is a common 30-exchange movement. Test the same ten pairs on each body with restarts. Reuse across games and conditions contributes no new independent probes. No ball, measured tool movement, task performance or retention test.

Use `python -m scripts.continual.borrowed_motion` after CL949. Recorded Python CPU 1.43 s excluding Node.
