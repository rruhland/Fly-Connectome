# CL314 · Preparing from remembered reach intervals lost returns

[Plan](PROTOCOL.md) · [Policy](../../scripts/continual/reach_reserve.py) · [Audit](../../scripts/continual/reach_reserve_score.py) · [Results](results.json)

All three players used CL312 online optical adaptation from the first incoming ball, starting independently for each group. Only movement between the legal arm receipt and the next incoming cue could differ directly. Subsequent camera readings, memory writes, opponent choices and later openings can diverge. First public inputs through each opening cue matched across roles.

| Movement before next cue | A scores | B scores | Total | Zeros | Later contacts / offers | Later legal |
|---|---|---|---:|---:|---|---:|
| Reduce excess travel | 0, 4, 2, 2 | 2, 0, 1, 0 | 11 | 3 | 8 / 11 | 6 |
| Hold reference | 0, 2, 5, 1 | 3, 1, 1, 0 | 13 | 2 | 10 / 13 | 7 |
| Pursue starting reference | 0, 5, 4, 1 | 2, 0, 0, 0 | 12 | 4 | 11 / 12 | 8 |

Stop this version. Compared with holding it lengthened two games and shortened three across the eight starts, tying group A and losing two returns on B. The method remembered one successful goal per practice input and every subsequent requested goal, with an assumed speed budget of 2.6 rad/s over the available time. It applied the average signed distance from current reference to each goal's reachable starting interval independently on each axis. It learned neither the speed bound nor dependence between axes. Returning to the initial reference made more later contact per opportunity, but produced two additional zeros across the two groups. A later zero cannot be attributed directly to recovery on that same opening.

Astra 6.3 high shared_motor_prior proposed using distances to acceptable starting intervals and learning their widths. The primary implemented this simpler fixed-width baseline and the native comparisons. No Codex usage telemetry. All 24 games terminated in actual arm failure. Native replay verified all recorded actions, joint histories, events, placements and counts. No individual policy call missed 16.67 ms. Rendering still exceeds the deadline on many ticks. Worker CPU 249.73 seconds. Different launches from CL312, familiar from CL242.

In a scratch checkout under CL161 settings run `python -m scripts.continual.reach_reserve live INDEX` then replace live with replay for each index 0–5. Index is twice the role number plus panel. Use separate affinity sets when running multiple roles concurrently. Run `python -m scripts.continual.reach_reserve_score` to audit.
