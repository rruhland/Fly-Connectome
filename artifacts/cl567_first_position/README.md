# CL567 · Keeping the first measurement accelerated a bad command

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/first_position.py) · [Verification](../../scripts/continual/first_position_score.py) · [Evidence](results.json) · [Range test](../cl568_ray_seed/README.md)

The scheduled first public velocity is a finite difference between exposures zero and two. Recover the first position from the second and this velocity using the known simulated interval. Keep that position in the usual crossing estimator. Three measured positions now suffice at tick eight, one 30 Hz exchange sooner. No extra frame, earlier delivery, action timing offset or change to the joint inverse. The fixed cadence here is specific to this simulated stream.

| Same releases as CL560 | High − | High + | Shifted − | Shifted + |
|---|---:|---:|---:|---:|
| Qualified flights | 1 | 4 | 14 | 17 |
| Ordinary | 7 | 14 | 18 | 13 |
| Lead vs historical stationary, ms | 77.1 | 77.1 | 60.4 | 60.4 |
| Seconds before stop | .83 drop | 2.13 drop | 5.30 rim or underside | 6 cap |

The first nonzero movements came at tick 8 instead of 10. All four separated by at least two encoder counts well before contact. The high rig lost 16 flights and only tied the stationary total there. **Reject unconditional reuse.** On that rig the first packet implied lateral speed of −.468 m/s followed by −.043 and −.028. It caused an eight-count wrist command. At exposure zero there is no earlier wrist view to pair with the next wrist frame. The outside-only range uses apparent size. Later exposures can use triangulation. See CL568 for the controlled comparison, and [CL569](../cl569_passive_start/README.md) for matched encoder alignment.

Run `python -m scripts.continual.native_batch first_position 0 1 2 3` with CL524 settings then `python -m scripts.continual.first_position_score`. Four native tapes, masked reissue and unchanged observations through the first new command. Primary, 102.53 CPU seconds.
