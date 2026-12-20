# CL663 · A downward displacement can move the racket up

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/height_transport.py) · [Verification](../../scripts/continual/height_transport_score.py) · [Results](results.json) · [Limits audit](../../scripts/continual/height_limits.py) · [Limit counts](limits.json) · [Tests](../../tests/test_height_transport.py)

Independent diagnosis by table_contact on CL660 later shots found nearest observed ball-to-face-center distances of 91–117 mm in six faults without a readable departure and 12–68 mm in 13 legal returns. On CL651 twice, the median absolute vertical gap for 13 such faults was 79 mm while execution at forecast time was off by just 7 mm. These observational estimates can conflate errors in time, prediction and pose. The agent proposed moving the entire sequence while preserving the normal and drive. Primary designed, implemented and verified a matched intervention on CL510.

At the observed starting reference, use the local TT1065 body tangent at each predicted effect to offset each requested joint position and its velocity. The cost weights unit change in face normal like .2 m position change. No search or access to the ball after the initial cue for selecting the shift. CL640 computes commands from public encoder feedback. Reissue every nominal action, require the CL640 control and original rolling actions and outcomes to match. Stability requires also winning under both ±1 mm perturbations.

| Requested mm | Achieved mm | Absolute angle ° | Absolute forward speed change m/s | Legal / 93 | Stable | Stable saves | Wins lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 60 | 52 | 0 | 0 |
| −65 | +8.48 | 10.69 | .236 | 18 | 5 | 1 | 47 |
| −35 | −8.49 | 4.28 | .149 | 36 | 27 | 2 | 28 |
| +35 | +38.64 | 1.71 | .062 | 34 | 19 | 0 | 26 |
| +65 | +70.65 | 4.28 | .234 | 11 | 4 | 0 | 50 |
| Height rule | | | | 36 | 23 | 1 | 31 |

Medians are at the forecast tick across 92 complete sets. In one set two branches ended at 33 observations before forecast tick 34, so the initial verifier stopped. Excluded that set only from the pose summary. All 93 outcomes count. The height rule rounds the difference between forecast height and the practice median (1.034 m) to the nearest of the five shifts. It saved seven, one stable. Even with hindsight only two distinct original losses became stable and none were noncontacts. Stop the family.

Post hoc, when requesting −65 mm the shoulder came within .01 rad of its limit in the final four samples up to the forecast in 68/92 sets vs 32/92 unchanged. The median number of shoulder commands at the cap before the forecast rose from zero to 9.5. The local linear change assumes freedom that is often absent. These observations show saturation. Reachability of individual shots remains open. Test movement alternatives actually observed near the limit before adding new error feedback.

Run `python -m scripts.continual.native_batch height_transport 0 1 2 3`, then `python -m scripts.continual.height_transport_score` and `python -m scripts.continual.height_limits`. 76.09 CPU seconds.
