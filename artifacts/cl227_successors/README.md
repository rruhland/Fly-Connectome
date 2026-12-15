# CL227 · Where the subsequent balls break down

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/successor_cuts.py) · [Interventions](../../scripts/continual/successor_trials.py) · [Scorer](../../scripts/continual/successor_score.py) · [Results](results.json)

On the actual online stream from [CL225](../cl225_path_games/README.md), first earned shots were 19/28 legal, later shots 15/34. Replay every game, preserve the previous racket stroke and recovery and intervene only from the credited cue. Reapply the exact online forecast or substitute the frozen or simple drag forecast for this shot. Separately score all four nearest paths from distinct practice examples with the current online forecast. Always update with the actual online incoming history. All 62 original awards and contact indicators reproduced. The 28 first comparisons matched [CL226](../cl226_arrival_writes/README.md) for nominal and stable results. A nominal failure is never stable, including when a tested height perturbation wins.

| Forecast or availability | A first of 15 | B first of 13 | A later of 23 | B later of 11 |
|---|---:|---:|---:|---:|
| Online | 12 / 8 | 7 / 2 | 11 / 9 | 4 / 3 |
| Frozen | 8 / 7 | 6 / 3 | 11 / 9 | 5 / 3 |
| Drag | 9 / 8 | 6 / 5 | 10 / 7 | 7 / 7 |
| Any of four online paths | 14 / 13 | 10 / 8 | 13 / 11 | 7 / 7 |

Cells show legal / stable under both ±1 mm offsets. The four-way row is a hindsight bound. It cannot be used for control. Neither advancement rule passed.

* Freezing on later shots saved no failures in A. It gained two and lost one on B. Both roles have twelve stable later wins overall. Blaming online updates for the decline would overstate the evidence.
* The four online paths together could save five of the 19 later failures. Only one of those saves restored missing contact. Four converted an earlier contact into a legal exit. **Fourteen later balls had no legal option.** Seven had no contact among the four. The other seven had contact but no legal exit.
* The later balls are different. In an exploratory comparison their median projected height was 0.97 m versus 1.12 m, longitudinal speed 3.45 versus 2.81 m/s and time to the receive plane 24.7 versus 28.8 control ticks. Within later shots the 14 uncovered inputs actually had more median projected time than the 20 covered ones, 27.0 versus 22.1 ticks. Initial command saturation counts were similar. There is no simple case for just increasing lead.

Stop tuning this observer or selecting among the same four proposals. Test whether changing the joint state carried from the previous return restores paths on these arrivals, then separate body preparation from a gap in practiced strikes. A new proposal needs to add usable movements across different launches and preserve successes.

Use the CL161 environment from the repository root. Run `python -m scripts.continual.successor_cuts` and `python -m scripts.continual.successor_trials` to generate missing shards. Recheck with `python -m scripts.continual.successor_score`. 784 branches plus 32 native game reissues, 196.37 worker CPU seconds.
