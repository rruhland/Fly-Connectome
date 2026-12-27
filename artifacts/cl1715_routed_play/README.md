# CL1715 · The learner recognized the returning arm but earned no extra lifts

**The memory bank recovered the original response in all four setups.** It cut error over the first five intervals of the first drop back from 1.58 to .77 encoder counts compared with retaining only the latest response. Commands changed on all eight restored drops. Every powered score tied at both height thresholds.

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/routed_play.cjs) · [Simulation](../../scripts/continual/routed_play.py) · [Independent audit](../../scripts/continual/routed_play_score.py) · [Scores](results.json) · [Return comparisons](restoration.json) · [Figure source](../../scripts/continual/routed_play_plot.py)

![Six drops per setup with the changed actuator at drops 3 and 4. Comparing prediction and scores.](restoration.svg)

## What the arm learned

Move [CL1711](../cl1711_predictive_switch/README.md)'s unlabeled observer into [CL1709](../cl1709_plant_switch/README.md)'s coupled camera simulation. The actor starts with the table-derived joint prior. Each new encoder reading changes how much the actor trusts each remembered response. At the same time, each candidate learns from its own prediction errors. The direct joint controller uses the weighted response immediately. Keep only the winning candidate's updates between drops. No timing or identity of the change reaches the actor. The original motor already practiced bouncing.

During Ready use the 60 available command and encoder packets, then clear transient taps before activation. The full bank can retain eight responses. Latest keeps one winner and compares it to the same fresh prior. Blind skips the Ready packets for assignment and learning, with all normal preparation and active feedback retained. Python reconstructed every posterior weight and command from public data. All 6,300 new reads reissued from detections and all 12,192 actuator receipts matched. CL1709 supplies the unchanged comparison recordings.

| Controller | Powers | ≥50 mm | Initial / changed / restored | Reached one / two | Rapid turns measured / issued | Peak stop travel ° |
|---|---:|---:|---:|---:|---:|---:|
| Shared online estimate | 27 | 27 | 10 / 10 / 7 | 20 / 7 | 18 / 17 | 3.12 |
| Reset | 27 | 26 | 9 / 10 / 8 | 20 / 7 | 18 / 17 | 3.12 |
| Fixed | 27 | 27 | 10 / 10 / 7 | 18 / 9 | 21 / 22 | 3.37 |
| Full bank | 26 | 26 | 10 / 8 / 8 | 20 / 6 | 20 / 21 | 2.93 |
| Latest | 26 | 26 | 10 / 8 / 8 | 20 / 6 | 21 / 23 | 3.31 |
| Blind | 28 | 28 | 10 / 10 / 8 | 21 / 7 | 18 / 18 | 3.12 |

Median one, no triples or false activations, first offers 1 / 0 / 1 / 2 for all. The full bank lost on 170912, 170922 and 170930 vs shared, gaining on 170904 and 170915. Blind matched or beat full on every release, recovering 170912 and 170922. Compared with shared it lost one second lift on 170930, so removing setup 1 or 2 erases the net gain. Blind changes both assignment and fitting. It cannot isolate recognition timing. Median measured speed fell 20.02 → 19.41°/s and measured jerk per speed rose 437 → 461 s⁻² with full vs shared on common intervals. Keep the original player.

## Why the retrieval result matters

Full and latest had identical commands, visual observations, encoder and simulated position histories on all 16 drops before restoration. The first preparations and passive contacts back were identical. The original estimate started active play with 99.7%, 86.1%, 92.0% and 99.3% weight in the full bank. The winning identities across the six drops were A A B B A A for all four full banks. Latest learned a third estimate. Before the next contact the two controllers differed by up to 2–14 counts on a joint, with first changes 120–313 ms ahead. On 170905 full increased paddle speed at contact from 104 to 153 mm/s but both earned one powered lift. On 170914 speed increased from 2 to 19 mm/s, still below threshold. The second restored preparations can differ as a consequence of earlier actions.

For a separate prediction test all observers received the shared player's movements. Across 24 drops, first-five mean absolute error fell 1.510 → .950 counts with full. Latest scored 1.121 and blind 1.108. On the first restored drop full beat latest over five reads but lost on the very first interval (.366 vs .303 counts, shared .192). Prediction improvement on a recorded movement does not guarantee better play.

## Reproduce

Use the [CL1709 environment](../cl1709_plant_switch/README.md#reproduce) and committed parent studies. Start with this directory containing the protocol alone. CPU 412.70 s for acquisition, scoring and replay plus .79 s for the final plot and restoration audit.

```sh
for g in 0 1 2 3; do
  for mode in route recent blind; do
    .venv/bin/python -m scripts.continual.routed_play "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.routed_play_score "$g"
done
.venv/bin/python -m scripts.continual.routed_play_score
.venv/bin/python -m scripts.continual.routed_play_plot
.venv/bin/python -m pytest -q tests/test_routed_play.py
```
