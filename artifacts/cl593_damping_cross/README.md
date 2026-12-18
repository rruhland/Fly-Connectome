# CL593 · Does damping explain the two weaker first drops?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/damping_cross.py) · [Verifier](../../scripts/continual/damping_cross_score.py) · [Evidence](results.json) · [Original panel](../cl591_first_response/README.md)

Swap damping while preserving the launch, mounting angle, registered cameras, arm, other physics and initial experience within each pair. Both versions update from the same type of public signals. The empty control starts without the table-trained joint inverse and retains the same table-derived steering and effort. The eight new simulated runs and the eight original recordings passed masked command reissue. The survey was identical across each damping pair.

| Start | Damping 1.38, trained / empty | Damping .79, trained / empty | First changed visual packet / command, trained |
|---|---:|---:|---:|
| High A | 11 / 5 | 15 / 7 | 16 / 24 |
| High B | 7 / 6 | 5 / 6 | 18 / 24 |
| Shifted A | 11 / 3 | 12 / 7 | 16 / 26 |
| Shifted B | 7 / 4 | 5 / 6 | 18 / 24 |

Both B losses reversed at higher damping, but both A advantages persisted at lower damping. Neither factor alone explains which controller wins under the registered test. On the A starts the transferred learner gained one to four qualifying flights with lower damping. On both B starts it lost two. Counts cover at most six seconds. On high B at higher damping the practiced arm scored seven in 2.82 seconds while empty scored six in 4.12 seconds. Keep survival and flight count separate.

The first changed observation in the trained controller preceded the first changed command by 6–10 ticks at 60 Hz. This is a measurement opportunity. It does not establish that the controller inferred damping or that online updates improved it. No table score change or hardware use.

Use CL524 settings with the local wrist profile. Run `python -m scripts.continual.native_batch damping_cross 0 1 2 3` and `python -m scripts.continual.damping_cross_score`. Primary, 283.40 CPU seconds including verification.
