# CL349 · Better movement held up on 24 fresh starts

[Protocol](PROTOCOL.md) · [Allocation](../tt2419_cl349_roster/allocation.json) · [Player](../../scripts/continual/center_panel.py) · [Independent replay](../../scripts/continual/center_panel_replay.py) · [Audit](../../scripts/continual/center_panel_score.py) · [Results](results.json)

The **movement improvement replicated**. The online advantage over a frozen controller did not. This is a single development panel, with continuous memory throughout each online run and no between-game tuning. All three players faced the same 24 opening assignments. TT1126 checked the historical manifests for previous assignments, measured-release fingerprints and reservations. The allocator reported 2,940 paths with 2,856 unique path strings in the saved source map. The 24 starts plus 16 reserve launches also passed separate ID and fingerprint checks against earlier continual rosters. These inputs are now used.

| Player | Returns by six starts | Total | Median | Zero | Best | Opening legal | Later contacts / legal / offers |
|---|---|---:|---:|---:|---:|---:|---:|
| Center online | 26, 10, 10, 9 | 55 | 2 | 6 | 12 | 18 | 47 / 37 / 55 |
| Center frozen | 15, 13, 12, 11 | 51 | 1.5 | 6 | 7 | 18 | 38 / 33 / 51 |
| Original online | 12, 10, 3, 8 | 33 | 1 | 8 | 5 | 16 | 27 / 17 / 33 |

Against the same empirical updates with the old motor, the revised center readout gained 14 and 8 returns across the two halves. It saved four opening wins, displaced two and still led by 14 after removing its best start. The online arm made contact on every opening. Ten final faults went out and eleven landed on the arm's half.

Compared with center frozen the gains were +8 and −4, with one opening regained and one displaced. Eight streaks lengthened and seven shortened. The first streak went from four to 12 after a matched first movement. Removing that gain leaves an overall deficit of four. On this fixed ordering, the decline in block totals cannot distinguish growing interference from differences in shot difficulty. The online player made 79 updates on 79 offers. Median two and six immediate losses fail the requested qualification.

All 72 complete native games replayed with exact public command histories, independent shots and event checks. The opponent replied to all 55 center online returns using its first choice. 38 replies changed multiple dimensions and 20 followed an earlier multiple change. Lateral bounce range −.285 to +.400 m, depth .486 to 1.252 m, forward pace 2.34 to 5.09 m/s, angle −20.7° to +18.8°, vertical speed 1.67 to 3.48 m/s and spin magnitude 6.9 to 53.2 rad/s. The results include quartiles. This cannot establish complete reachable coverage or a 99% reply rate.

The online policy took .89 ms p99 and at most 12.57 ms over 8,404 cycles. Camera-inclusive p99 reached 38.13 ms with 1,338 deadlines missed under concurrent rendering. Worker CPU 744.69 seconds excluding allocation, builds and scoring. In a CL161 scratch environment with the existing allocation run `python -m scripts.continual.native_batch MODULE 0 1 2` for `center_panel` then `center_panel_replay`. Verify with `python -m scripts.continual.center_panel_score`.
