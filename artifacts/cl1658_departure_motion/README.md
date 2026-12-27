# CL1658 · Early sideways motion and the next two lifts

[Protocol](PROTOCOL.md) · [Offline practice](../../scripts/continual/departure_motion.py) · [Fit](fit.json) · [Fixed images](../../scripts/continual/departure_replay.py) · [Replays](replay.json.gz) · [Direct motor](../../scripts/continual/departure_motion.cjs) · [Active play](../../scripts/continual/departure_play.py) · [Score](../../scripts/continual/departure_motion_score.py) · [Results](results.json) · [Tests](../../tests/test_departure_motion.py)

**Two consecutive powered hits on two of 24 active simulated releases, up from one.** The new motor lost a first hit, leaving the total at 22. It slowed the sideways escape enough to meet 165231 again at 73 mm from the center of a 76 mm disk. On 165221 the previous rate motor's second rise of 46 mm fell to 43 mm. Keep the original player.

## Learning the consequences of direction

During each activation use timestamped side positions through 136 ms after the estimated first low. Read the last position, the latest bounded secant and its change since the approach. Update whenever another mark arrives. The motion uses the [CL1600](../cl1600_monotone_drive/README.md) pitch rates plus a 56-weight residual, sharing a common effort and adjusting each joint using the estimated response, tracking error and axis. Retain the chronological encoder observer, [CL1613](../cl1613_camera_brake/README.md) limits, measured-gap vision in active play and original non-pitch control. The learned weights are fixed in the test, while the existing body and optical learners still update.

In assisted practice the physics evaluator now records radial distance even at a crossing beyond the disk. This gives graded error on misses without awarding any extra contact. Charge for distance, weak outgoing energy, low lift, acceleration and prior hits displaced. Radius and physical contact measurements never reach the actor. Use 32 rounds of mirrored perturbations on 56 recorded offers with two responses each and either recorded or zero disturbance. Twelve seed IDs recur across practice series. Keep prior camera and other-axis records fixed. Replay confirmed identical contact records and scores with and without the extra measurement across 320 cases and six players.

| Recorded images | Carrier | New | No side information | Reversed side | Frozen pitch observer | Reset pitch observer |
|---|---:|---:|---:|---:|---:|---:|
| 224 practice cases | 230 | 256 | 239 | 231 | 230 | 251 |
| 96 CL1555 tests | 83 | 79 | 79 | 79 | 78 | 79 |

Practice reached 60 pairs vs 41, gaining 27 hits and losing one. The second row repeats 24 other releases on two laws and two response assignments. Among offers with a first score, crossings outside the disk at contact three fell from 19 to 13, but first scores fell from 70 to 65. The readout added two hits and lost six. Gains from side information and earlier body experience did not generalize. Scoring at 40 mm would have changed the comparison to 100 vs 98. Keep 45 mm and strictly above 50 mm/s upward before expiry, starting at contact two.

## Active images and motion

Repeated the four [CL1652](../cl1652_gap_transfer/README.md) installations including interrupted views, changed and restored directions, materials, commands, motion and subsequent camera feedback. All three players activated 22 times. No motion activation on the four held offers. Each achieved median one, all four opening releases scored, no triples. No freeze or reset claim on this active comparison.

| Player | Hits by setup | .62 / .78 | Opening / changed / restored | ≥1 / ≥2 | Rapid command / encoder turns | Measured speed °/s | Jerk/speed s⁻² | Peak travel ° |
|---|---|---|---|---|---|---:|---:|---:|
| CL1652 carry | 6,3,7,6 | 12 / 10 | 8 / 8 / 6 | 21 / 1 | 51 / 16 | 16.69 | 531 | 1.96 |
| CL1600 carrier | 6,3,6,7 | 12 / 10 | 7 / 9 / 6 | 21 / 1 | 13 / 9 | 18.03 | 457 | 2.32 |
| New | 6,3,5,8 | 11 / 11 | 7 / 9 / 6 | 20 / 2 | 21 / 5 | 18.43 | 441 | 2.48 |

Compare motion over the three-way intersection across all five axes. Travel is the maximum path length during the half second after expiry. Quieter encoder motion during the joint window came with more travel after the stop. Compared to CL1652, both new players lost the pair on the first attempt at installation two and reached two on 165230. Only the learned residual added 165231. The extra hit came with three millimeters of radial margin. The real Desk records show neither this release nor these commands.

## Reproduce

In the CL1652 environment with generated files absent run modules under `scripts.continual` in order. Use `departure_motion` then `departure_replay`. Run `departure_play G MODE` for G from 0 through 3 with carrier and learned. Run `departure_motion_score G` for each and once without arguments. Reissued 4,200 reads from stored detections, checked all five actuator histories and independently reconstructed 568 learned and 557 carrier decisions. Recorded CPU seconds were 43.88 practice, 7.97 comparisons and 408.15 active and verified. Excludes a repeated group-zero verification following a file naming collision. The archived CL730 scorer is unchanged.
