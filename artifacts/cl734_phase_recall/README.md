# CL734 · Remembering timing by observation count tied a fixed 10 ms advance

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/phase_recall.cjs) · [Restarts](../../scripts/continual/phase_recall.py) · [Scoring](../../scripts/continual/phase_recall_score.py) · [Results](results.json)

**Stop this timing correction.** The first public forecast on the next flight could be biased differently from the last one on the previous flight. Learn separate errors for three, four and five or six observations. The same terminal label from CL733 applies to the preceding approach's raw estimates. One observation per phase and activation, clipped to ±40 ms, with 0.25 prior mass at zero. Only sums and counts cross a process restart. The original within-drop body and optical updates continue.

Four independent sequences switched between CL732 rolled normal and rolled slow, repeated and returned. Two of each order. The pitch response and blade frequency change between histories only. The first offers gave one pair of four with every method. Lead, phase, global and reversed produced identical issued commands initially. Table below counts every subsequent offer including a shared missed release on 73411.

| Timing | Pairs on switch, repeat, return | Total pairs /12 | Active hits | First / last forecast error, ms | Near ready | Reversals |
|---|---|---:|---:|---:|---:|---:|
| No carry | 0, 0, 2 | 2 | 11 | 12.2 / 10.7 | 9 | 10 |
| Always 10 ms earlier | 1, 2, 2 | 5 | 17 | 13.7 / 9.8 | 7 | 10 |
| By phase | 1, 2, 2 | 5 | 16 | 14.2 / 12.3 | 7 | 13 |
| Global | 1, 1, 2 | 4 | 15 | 15.4 / 12.0 | 6 | 11 |
| Exchange early and late | 1, 0, 2 | 3 | 14 | 16.6 / 11.7 | 7 | 10 |

All 11 authorized later offers changed commands with the phase memory. Gains vs no carry were 73406, 73407 and 73415 with no losses. Exactly the same pairs succeeded with a fixed advance. First-update error grew vs no carry on each history. Error averages absolute time differences at the first or last available forecast before the actual encounter, 11 seconds and 10 thirds. The estimated contact sequence may misalign with the physical one. Median jerk per speed rose from 678 to 738 s⁻² and total late hold travel from 2.47 to 4.01°. Prediction, play and movement screens all failed. No physical or table retention test.

CL711 environment with Node. About 231.03 Python CPU seconds excluding restarts of Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.phase_recall "$k"
done
python -m scripts.continual.phase_recall_score
```
