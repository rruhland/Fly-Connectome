# Rescuing the opening can cost the rest of the rally

Run `python -m scripts.experimental.tt870_opening_protection run`. [Design](protocol.json) · [Scores](summary.json) · [Reference](../tt861_dual_retention/README.md)

Continue TT859 exactly as TT861 did. Before the first award in each new streak, apply the fixed TT836 learned clearance estimate on the ordinary movement. At the unchanged alarm threshold apply the TT835 lift. Continue updating movement competence and timing each stroke. After an opponent miss, a new serve maintains the streak and the lift remains disabled. A serve without a delivered opening does not consume the one eligible receive.

| TT850 position | Assignment | TT861 | With lift |
|---|---:|---:|---:|
| 1 | 3006 | 0 | 21 |
| 3 | 9706 | 59 | 2 |
| 13 | 12307 | 74 | 1 |
| 23 | 11475 | 0 | 11 |

All four changed games ran live through arm failure. All others reproduced the original commands and activation flags with the new memory. Across the 24 the immediate count fell from three to one. Median fell from 26.5 to 21, ten reached 30 versus twelve, and 1,338 of 1,340 legal shots got replies. Keep TT861 for continued testing. Do not infer an expected cost of 98 returns from the two shortened games. Test alternate replies to measure short-term sensitivity. This historical comparison is separate from any fresh evaluation.
