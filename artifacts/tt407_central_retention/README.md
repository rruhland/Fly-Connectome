# Does the direct arm repeat its central rallies?

Coaching from positions the arm reached during six practice points improved play on a second, larger set of 24 previously unused starts. The arm then played complete simulated points with its model frozen. Each tick it read current camera and joint observations and issued a joint command. The table-tennis teacher participated only during the earlier training. The original visual phase rules and depth estimate still help organize the direct policy.

| On the same 24 starts | Before coaching | After coaching |
|---|---:|---:|
| Legal returns / actual opponent deliveries | 21 / 44 | 73 / 94 |
| Legal openings / actual opening deliveries | 13 / 23 | 20 / 23 |
| Legal returns on subsequent deliveries | 8 / 21 | 53 / 71 |
| Median arm returns per assigned point | 1 | 2 |
| Points reaching 5 / 10 returns | 0 / 0 | 5 / 2 |
| Longest rally in this set | 2 | 12 |

Seventeen points lengthened, six tied and one shortened. All 23 delivered openings matched exactly. The new policy converted eight touched faults into legal returns, lost one previously legal opening, and contacted a previously untouched ball that still faulted. Later shots changed when the arm gave the opponent a different return. The earlier TT386 direct controller was run as an additional historical comparison after the two scored roles were started. It made 22/45 legal returns, with median 0.5 and one point reaching five.

The 94 deliveries to the coached arm spanned −13.7 to +14.8 cm laterally at the common receive line 1.10 m from the net. Nineteen deliveries touched and faulted and two missed the paddle. Every point ended naturally. Three eligible far delivery failures were retained (14348 opening, 12524 following nine arm returns, 4716 following two). The opening failure on 14348 also occurred under both other policies. Fifteen further opponent requests on the coached side had no legal feed. All offers and terminal outcomes are in the ledger.

Independent command-only replays reproduced all 24 coached points and all 94 delivered balls, including every native event, landing and score. Sixty-one deliveries crossed a time-matched reachable patch before contact and the arm demonstrated reach on the other 33 by physically touching them. Both untouched misses crossed a reachable patch. [All native replay and reach receipts](replayed-reach.json.gz)

![Paired results and achieved shot locations](held-games.png)

This result corroborates a central skill. Wider mixed shots are a separate challenge. In the earlier six-start wider assessment the same fixed checkpoint made one return versus two before coaching. Practice now extends to states the arm reaches on those wider receptions, while continuing central rally work. The iterative training design is related to collecting corrective labels in states visited by the learner. [Source lesson and first held panels](../tt404_center_handoff/README.md) · [13-return central replay](../tt404_center_handoff/media/central-13.mp4) · [Ross, Gordon and Bagnell](https://proceedings.mlr.press/v15/ross11a.html)

[Assigned launches and model hashes](central-plan.json) · [Full results and per-offer grades](results.json) · [Direct policy after practice](central-corrected.json.gz) · [Parent policy](central-base.json.gz) · [Original direct reference](central-original.json.gz)
