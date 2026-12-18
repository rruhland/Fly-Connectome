# CL488 · Does a live feedback gain carry to a new roster?

[Plan](PROTOCOL.md) · [Assignment](../tt2422_cl488_roster/allocation.json) · [Player](../../scripts/continual/fresh_revision.py) · [Scorer](../../scripts/continual/fresh_revision_score.py) · [Evidence](results.json) · [Development study](../cl486_live_revision/README.md)

Lock the CL486 rolling feedback rule before assignment, scan 2,943 source manifests and reserve 24 fresh complete starts and 16 continuations. Check launch IDs and physical fingerprints against earlier rosters. Start with an empty optical gain fit, keeping the acquired movement and directional preference fixed. Continue learning during play and across starts. No changes to shots or retrying a fault. The three policies use matched initial conditions. Changes to arm motion also change later shots.

| Player | Legal returns | Median | Immediate failures | Reached three | First / second half | Best |
|---|---:|---:|---:|---:|---:|---:|
| No revision | 80 | 3 | 0 | 17 | 39 / 41 | 6 |
| Fixed unit revision | 84 | 3 | 0 | 16 | 45 / 39 | 9 |
| Rolling revision | 98 | 3.5 | 0 | 18 | 46 / 52 | 13 |

**Rolling revision improved over unchanged play on both panels.** The new launches were more favorable for the original player too. Its median was three here and two on CL486. The zero immediate failures on this panel were shared by all three policies. Keeping zero across more launches remains open.

Only three streaks lengthened relative to the original and none shortened. Launch 4099 went from two to nine, 6155 from four to thirteen and 5914 from six to eight. Removing the best gain leaves +9. The first differing revisions on those shots scaled the second prediction by about .76, .85 and .87 respectively, after weighting velocity surprise. The evidence is concentrated. A one-sided sign test on just three non-tied games would give .125 under independent fair signs, and continual updates also link the games. No population-level reliability claim.

The rolling coefficient beat fixed unit by 14 here, with three left after omitting its largest gain. It lost by three on CL486. The unit version alone failed the fresh median screen. Keep the ability to revise within a movement. Do not yet attribute a repeatable advantage to continued learning of the coefficient. The learned part uses the later incoming track from all readable attempts before the outcome, including eventual faults. It still relies on an assisted cue, movement library and recovery. None of these players qualifies for the long-streak objective.

## Verification and limits

All 72 complete streaks passed exact command reissue and independent native replay of score, placements and events. One unavailable opening was served again from count zero in every policy. The two opponent misses for the unit version preserved counts five and six. Subsequent serves earned no credit. Rolling received 98 replies on 98 returns. The opponent used its first choice 96 times, second once and third once. One panel does not establish a 99% population reply rate.

On the rolling run 79 replies changed several dimensions and 52 involved consecutive changes by the CL349 definition. Observed lateral bounce position ranged from −.292 to +.383 m, depth .252 to 1.274 m, forward velocity 2.30 to 4.98 m/s, angle −22.24 to +19.88°, post-bounce upward speed 1.59 to 3.55 m/s and spin magnitude 4.09 to 54.36 rad/s. This is realized variation in the existing evaluation course. Coverage of every reachable shot remains unverified. The reported direction-match fields in the legacy summary use the alternating requested sign, independent of the selected key.

The rolling policy p99 was 1.00 ms and max 8.17 ms over 13,085 cycles. The full camera and simulation path exceeded 16.67 ms on 1,873 cycles, p99 43.55 ms. No physical timing claim.

Use CL486 settings with the committed assignment. The allocator refuses to overwrite a roster. Run `python -m scripts.continual.native_batch fresh_revision 0 1 2`, repeat with slots 4–6, then `python -m scripts.continual.fresh_revision_score`. Primary, 1,453.40 worker CPU seconds in 347.73 + 236.69 elapsed.
