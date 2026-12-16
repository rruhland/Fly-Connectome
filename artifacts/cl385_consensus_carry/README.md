# CL385 · A changed command often leaves the outcome unchanged

[Plan](PROTOCOL.md) · [History and branches](../../scripts/continual/consensus_carry.py) · [Scoring](../../scripts/continual/consensus_carry_score.py) · [Evidence](results.json.gz)

Rebuilt all 81 CL384 robust writes from public observations, 57 wins and 24 faults. Verified identical coefficients before every offer. On the 24 matched CL370 openings use only information available at that start. For 31 playable CL371 openings on disjoint launches, freeze each snapshot before the probe. One feed (12015) was unplayable. Entries are legal / stable under both ±1 mm perturbations.

| History | Matched | Disjoint |
|---|---:|---:|
| Zero | 22 / 19 | 26 / 22 |
| Robust | 23 / 22 | 26 / 24 |
| Omit last | 23 / 22 | 26 / 24 |
| First only | 23 / 22 | 25 / 23 |
| Latest only | 20 / 17 | 23 / 22 |
| Wins only | 22 / 21 | 26 / 22 |
| Faults only | 22 / 21 | 25 / 24 |
| Reversed | 22 / 18 | 25 / 21 |
| Unweighted | 12 / 9 | 9 / 2 |

Removing the last observation changed 23 command arrays on matched openings and no legal outcomes. First alone also saved 8648. On separate openings snapshots after 1, 6, 12 and 24 complete starts gave 26/23, 26/24, 25/23 and 26/24. Full carry and zero returned the same 26 shots. Both criteria failed. No general legal gain and no evidence that both classes of outcomes were required. Unweighted here processes the robust player's trajectory. The live empirical agent experienced its own trajectory. This test says little about responses earned during a streak.

Under CL161 settings run `python -m scripts.continual.native_batch consensus_carry 0 1` and `python -m scripts.continual.consensus_carry_score`. 1,646 native branches, 83.48 CPU seconds, 106.7 s elapsed during concurrent verification.
