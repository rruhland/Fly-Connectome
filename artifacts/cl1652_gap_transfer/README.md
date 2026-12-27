# CL1652 · Recovering a ball between lost detections

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/gap_transfer.py) · [Scoring](../../scripts/continual/gap_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_gap_transfer.py) · [Figure](../../scripts/continual/gap_transfer_plot.py) · [Desk check](desk.json)

**Ten of twelve interrupted drops scored with measured recovery, up from zero. The twelve clean comparisons kept their eleven scoring drops.** Across 24 simulated releases, powered hits rose from 11 to 22. The arm-response learner, its frozen control and the version reset between attempts all scored the same. Only one drop reached two powered bounces.

![The first release on setup 2, showing measured wrist pitch and the difference between a held contact and an active lift](recovery.svg)

At 267 and 333 ms on 165219 each returning external position was paired with a current wrist observation. The estimates were −1.60 and +0.79 m/s from visible positions 64 ms apart. The new player had two powered contacts with upward speeds of 236 and 103 mm/s. The original player's 57 mm/s contact came 198 ms after tracking expired. The paddle can still be moving while the controller holds its last command.

## New conditions

Four simulated installations each received six fresh launches and one held control. Each changed material and direction at the third drop and returned to its original conditions at the fifth. Each phase had one unaltered drop and one with the first and third external marks at or after stamp 200 ms removed. The order was counterbalanced by installation. There were 21 actual losses of 24 assigned per player, as three were already missing. The [CL1649 observer](../cl1649_measured_gap/README.md) supplied 24 short secants in each recovery arm, including two from naturally missing detections on unaltered 165212 and 165230. No artificial positions or later stamps entered the controller.

The four setups changed wrist translation and pitch, inverted actuator assignment, switched the exposure clock and changed the rendered room. **The fresh external seed changed wall texture only.** Inspection of [the renderer](../../scripts/continual/scene_vertical.py) showed the lens geometry uses the original camera index. The wrist camera moves with the hand with simulated flex. These are new combinations of familiar components and cannot establish generalization to unseen lenses. Keep that distinction when reusing this panel.

| Observer and body response | Hits by setup | First drops, hits | .62 / .78 | Opening / changed / restored | ≥1 / ≥2 | Median |
|---|---|---|---:|---:|---:|---:|
| Original cap, updating | 3, 2, 3, 3 | 0, 1, 0, 1 | 6 / 5 | 4 / 4 / 3 | 11 / 0 | 0 |
| Short secant, carry | 6, 3, 7, 6 | 1, 1, 2, 1 | 12 / 10 | 8 / 8 / 6 | 21 / 1 | 1 |
| Short secant, reset | 6, 3, 7, 6 | 1, 1, 2, 1 | 12 / 10 | 8 / 8 / 6 | 21 / 1 | 1 |
| Short secant, fixed | 6, 3, 7, 6 | 1, 1, 2, 1 | 12 / 10 | 8 / 8 / 6 | 21 / 1 | 1 |

Every player activated on 22 releases and none of four holds. All missed 165214 and 165215 at activation. On 165211 the new player kept moving for ten additional intervals yet made no second contact. Eleven gains with no displaced score survived omission of any setup, with seven or more remaining. A recovered reading can change subsequent measurements, preparation and learning. The first offers have matching pasts. All use the same practiced bounce controller, table-derived response prior, optical and material learning. Only the pitch response estimate is frozen or reset in those two controls.

**Scoring audit.** Count consecutive lifts beginning at the second physical impact, requiring upward speed >50 mm/s, ≥45 mm rise and contact before the first stopped read. An initial diagnostic counted 14 baseline lifts before checking expiry. Three contacts on 165205, 165219 and 165223 crossed both thresholds only during the hold. The independent audit caught this. The final scorer retains each excluded count and tests reproduce all three exclusions. No competing arm had such an exclusion.

## Movement

| Player | Active intervals | Measured rapid turns, common / full | Speed °/s | Jerk per speed s⁻² | Median / maximum travel ° |
|---|---:|---:|---:|---:|---:|
| Original | 329 | 10 / 10 | 16.81 | 495 | 1.211 / 2.171 |
| Carry | 552 | 6 / 16 | 16.76 | 500 | .833 / 1.964 |
| Reset | 558 | 16 / 23 | 17.22 | 466 | .836 / 1.952 |
| Fixed | 553 | 12 / 26 | 17.04 | 474 | .955 / 1.955 |

Speed and jerk per speed are medians on the four-player intersection. The original held earlier on interrupted drops. Full sessions have different durations. No final step exceeded four counts on entry to a visual hold. Post-stop travel sums the five-joint path over 500 ms. [CL1654](../cl1654_response_consequence/README.md) compares the three memory variants on 544 shared intervals and shows the limited influence of prior learning during the later lift. Lower reversal counts coincide with lower speeds and greater normalized jerk.

## Practical limits

**Simulation only.** The observer met its interruption test. A substituted position can still prolong an activation incorrectly. See [CL1651](../cl1651_gap_identity/README.md) and [CL1653](../cl1653_candidate_match/README.md). Preserve the original hardware path, independent release checks and expiry. The [public Desk 65 optical log](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv) had 204 nonnegative-read entries and four empty ball radius records. Only one had detections to either side within 85 ms. The returning record on 57 had no wrist support. [Rechecking the public fields](../../scripts/continual/gap_transfer_desk.py) gives **zero potential natural opportunities** there, even ignoring exact wrist timing, size validity, speed, activation and expiry. The synthetic gain cannot explain a fix for those recorded failures.

## Reproduction

In the CL1616 environment in a copy with generated outputs absent, run `python -m scripts.continual.gap_transfer G MODE` for all groups 0 through 3 with base, carry, fixed and reset. Run `python -m scripts.continual.gap_transfer_score G` for each, then repeat the scorer without arguments. Generate the figure and physical-record check with `python -m scripts.continual.gap_transfer_plot` and `python -m scripts.continual.gap_transfer_desk`. The latter requires the pinned public Git object.

Replayed 8,400 control reads with stored detection and gate data, all actuator histories and 1,992 active pitch choices. The first baseline generation stopped on writing the cost manifest. All four repeated trajectories matched byte for byte. The first score verification stopped on the hold contacts and was repeated with explicit pre-expiry scoring. Recorded final runs and scoring used 639.88 CPU seconds, excluding incomplete and repeated verification, the initial baseline runs, figure, tests and review.
