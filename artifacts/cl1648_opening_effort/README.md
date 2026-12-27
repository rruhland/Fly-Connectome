# CL1648 · A bigger first rebound cost the next lift

[Protocol](PROTOCOL.md) · [Active simulation](../../scripts/continual/opening_effort.py) · [Joint readout](../../scripts/continual/opening_effort.cjs) · [Replay and scoring](../../scripts/continual/opening_effort_score.py) · [Results](results.json) · [Tests](../../tests/test_opening_effort.py)

**Reject both changes.** On 24 mixed releases the gentler approach raised the initial rebound by 3.6 mm on average across the 21 activations. Driving the same learned readout toward the incoming ball added 6.8 mm relative to the original. Neither made more pairs. All net hit losses occurred on the weaker rebound.

## What actually changed

Start the [CL1613](../cl1613_camera_brake/README.md) player from its practiced policy and response prior. On each read, get the initial arrival estimate by removing the projected flight from the first optical forecast. Until that estimated arrival, limit the change in shoulder, elbow and wrist pitch increments to two encoder counts. Ease uses the usual request to prepare for the following collision. Approach queries the practiced pitch weights at the time remaining to the first arrival. Both resume the original motor, keeping the actual history, encoder learning, joint limits and four-count brake near visual expiry. The new controls each affected 35 decision opportunities. New actions produce new images, subsequent contacts and experience. No assistance from the evaluator.

The motivating screen counted four reference first contacts moving downward by more than 40 mm/s from rounded displays. **There were five** at full precision, including −40.396 mm/s on 157012. This has no role in eligibility, training or grading.

| Motor | Speed at first contact, median mm/s | First rise, mean mm | Hits at .62 / .84 | ≥1 / ≥2 / ≥3 | First offers, hits | Room totals |
|---|---:|---:|---:|---:|---:|---|
| Original capped | −16.1 | 107.0 | 10 / 12 | 17 / 4 / 1 | 2 | 5, 3, 8, 6 |
| Ease | −4.5 | 110.6 | 8 / 12 | 15 / 4 / 1 | 2 | 5, 4, 7, 4 |
| Approach | +4.3 | 113.8 | 7 / 12 | 13 / 4 / 2 | 1 | 5, 5, 5, 4 |

Both protections earned an extra powered contact on 157013. Approach got two extra on that offer, plus one on 157012. On the first drop 157010 the approach motor lost a scoring lift as the second rise fell from 47 to 42 mm. On 157023 that same motor moved down at 11 mm/s on the second impact instead of up at 180 mm/s. It displaced two powered hits. The original just caught the rim at 157030, which both changes missed. Later offers include consequences of changed prior actions. Only the first offer of each group has an identical starting history by design.

| Motor | Rapid turns sent / measured | Measured speed °/s | Jerk per speed s⁻² | Observed stops | Subsequent travel median / maximum ° |
|---|---:|---:|---:|---:|---:|
| Original capped | 50 / 12 | 17.94 | 518 | 20 | .682 / 2.341 |
| Ease | 40 / 15 | 16.83 | 558 | 20 | .764 / 2.221 |
| Approach | 93 / 26 | 15.89 | 609 | 21 | 1.080 / 2.606 |

All-axis comparisons use common active reads. Fewer rapid turns in the request can still mean more in the arm. Travel is the path length over 500 ms after a visual stop, including verified held tail extensions. None entered a hold with a step over four. No held control activated. A powered streak starts at impact two and requires >50 mm/s upward speed, ≥45 mm rise and contact before expiry. All three medians were one. No hardware actions or deployment changes.

Rebuild in the CL1616 environment with these outputs absent. Run `python -m scripts.continual.opening_effort G MODE` for groups 0 through 3, modes ease and approach, then `python -m scripts.continual.opening_effort_score G` per group and the scorer once without arguments. Independent calculations recovered 585 original, 565 ease and 545 approach decisions. Reissue all 4,200 modified-player exchanges using stored detections and verify the actuator including preparation. Recorded CPU 431.90 seconds.
