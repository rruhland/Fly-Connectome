# What can the arm learn from short rallies?

Of 96 ordinary games, 54 ended with zero to four arm returns. The arm earned 68 legal returns in those short rallies. It recorded 305 camera-and-encoder movement fragments around those returns. The 21 zero-return games contributed no rewarded movement to the original motor bank.

We reconstructed what the learner actually recorded and verified its memory fingerprint before and after each of the 96 games. We added the movements from short rallies to the same pre-practice checkpoint as a dose-matched sample from longer rallies. Each memory receives 67 whole successful movements and 298 fragments, matched on fragment count and proximity in practice time. One seven-fragment short-rally movement had no counterpart and was omitted from both conditions. The original collecting policy learned across all games. The experiment isolates the experience retained from those games.

Each resulting arm plays the same 24 launches against a physically reactive opponent with updates frozen. Comparisons include the pre-practice and full-practice checkpoints. The protocol also reserves 24 new release IDs for confirmation. [Assigned games and movement provenance](protocol.json) · [Short-rally memory](short-bank.npz) · [Long-rally control](long-bank.npz)

| Memory on the 24 matched launches, all frozen | Arm returns | Opponent returns | Median | At least 5 | At least 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 153 | 176 | 3.5 | 10 | 2 |
| Full practice | 93 | 116 | 3 | 11 | 0 |
| 67 successful long-rally movements | 130 | 153 | 4.5 | 12 | 1 |
| 67 successful short-rally movements | 143 | 165 | 3.5 | 10 | 2 |

The short-rally experience gave 13 more returns than the equal long-rally dose, with ten longer games, eight shorter and six ties. Its paired 95% interval spans −1.83 to +2.92 returns per game. It made ten fewer returns than the original bank, with a paired interval of −4.29 to +2.96 per game. The short-versus-long comparison crossed the prespecified threshold for a fresh 24-release confirmation. [Every game, matched incoming and return counts](practice-comparison.json)

On previously unused release 14347, the original arm made three returns and the short-rally memory made 16. Both returned the identical first delivery the same way. On the second identical incoming ball, both scored again but the arm taught by short rallies sent a different shot back. The opponent physically reacted and subsequent balls diverged. The motor bank stayed frozen in each game. Separate native replays reproduced both single-launch rallies and found zero CAD penetrations. This shows that retained short-rally experience can improve a later game on an individual release. [Original three-return replay](prior-three.json) · [Sixteen-return replay after short-rally experience](short-sixteen.json)
