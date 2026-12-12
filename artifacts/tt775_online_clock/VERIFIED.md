# Two centuries after learning from earlier games

Both compact assignments belong to the historical TT615 roster. Each was a single continuous native point. TT478 answered every legal arm shot, and each ended with the arm returning onto its own half. There were no restarts. The two verifications each reconstruct the chain of earlier updates from an empty timing model and separately reissue all commands from the assigned serve under native physics. They check event, placement and command digests and articulated clearance through the terminal state.

| Assigned start | Returns | Earlier wins / faults | Controls | Native samples including final | Closest checked gap | Replay CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| [13035, fifth](witness-04.json.gz) | 105 | 112 / 4 | 10,137 | 81,097 | 15.07 mm | 119.2 |
| [5220, nineteenth](witness-18.json.gz) | 159 | 452 / 18 | 15,323 | 122,582 | 13.66 mm | 234.4 |

Both reports found zero penetration samples. The closest pairs were the base mounting plate and upper arm for 105 and the rival racket and table for 159.

## Did the learner actually make these decisions?

The [105 game](carry-04.json.gz) ran with live observations. The [159 record](carry-18.json.gz) first reused a matching TT768 trajectory after recomputing every movement window. We then [ran the entire game again](live-18.json.gz) with live cameras, the new online policy and the memory earned in the first eighteen games. That run used 163.5 CPU seconds. All signed commands, events, placements, active observation histories, timing estimates, updates and final memory matched the corresponding original records exactly. This is one 159 streak, also achieved by the fixed trigger on the same assignment.

In both cases an earlier estimate of at least 14 control periods left at cue +6 switches to the extended movement. The first differing stroke against reset produced a legal return for carry and an arm failure for reset.

| Decision | Reset | Wins only | Wins and faults | Later camera estimate |
|---|---:|---:|---:|---:|
| Fifth game, opening shot | 13.689 | 14.174 | 14.319 | 14.275 |
| Nineteenth game, sixth shot | 13.644 | 13.904 | 14.852 | 15.260 |

On the fifth start the wins-only learner also reached 105. On the nineteenth, carry and wins only had identical physical histories through 45,872 commands. Their 457 previous successful observations matched. Adding the 18 mistakes moved the estimate across the boundary. Wins only and reset both stopped at five. Rebuilding the estimator with equal weights also crosses the boundary. Removing any one mistake from the weighted estimator leaves it above 14. This supports a contribution from prior failures on that particular decision. Only the first changed stroke has paired incoming conditions. Subsequent gains cannot be counted as independent repairs.

[Attribution data](attribution.json) · [Prefix audit](../../scripts/experimental/tt775_attribution.py) · [Live runner](../../scripts/experimental/tt775_live.py) · [Native witness](../../scripts/experimental/tt775_witness.py) · [Command replay](../../scripts/experimental/tt462_streak_witness.py)
