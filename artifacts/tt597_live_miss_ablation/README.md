# Learning from new faults during actual play

The experiment removes new immediate loss labels and new delayed loss labels from the carried TT595 learning rule. Both learners have the same archive at the start, including earlier misses. Actual faulted balls still end the streak, and a changed control can lead to a different physical reply. The ablated arm ingests its actual remaining positive observations chronologically. Both arms have the same balanced motor exploration tickets, the same direct joint actions, the same TT478 opponent, and the same protocol of 168 training starts followed by 24 prospectively assigned closing starts. The primary comparison is between their actual completed streaks. [Protocol](protocol.json)

## Independent validation and cost

For the first 48 starts, the full carried learner was independently reconstructed using the reset learner as the sole possible source of a completed physical point. Before reusing physics the code recomputes *every* action choice, including unsettled selections, using the target learner's own current weights. A single disagreement discards the speculative readout and runs that point from service in native simulation. At every point end, all issued controls, public labels, model state, contacts, scores, opponent placements and recorded pending decisions matched the separately run native carried learner. The full history contained 473 updates. The course included 54 points, of which 27 qualified for reuse. Native target cost was 229.53 CPU seconds. Reusing qualifying points and verifying results took 206.35 CPU seconds for the invocation, plus 218.62 CPU seconds for the donor, giving **1.05× measured paired speedup**. The longest points are the likeliest to diverge. [Commissioning record](commission-48-summary.json)

On the first 96 separately completed carry/reset starts, 61 of 111 entire points qualified, but these points accounted for 114.67 of 461.68 native target CPU seconds. Including identical portions before the two learners selected different movements would cover 25,579 of 45,741 target command clocks, or 253.77 native CPU seconds. Charging the independently simulated donor yields an ideal paired ceiling of 1.36× before observer copying or learner replay. The 1.94× measured in an earlier one-choice-per-point course was specific to that pair. [Exact common command prefixes and timing](physical-prefix-cost-96.json)

Across the completed 192, 88 of 214 points met whole-point equality, covering 161.88 of 1,033.13 native target CPU seconds. Exact prefixes before the first differing motor choice covered 47,984 of 98,728 target clocks and 484.45 native CPU seconds. Even if state forks and replay were free, charging the donor would limit total speedups for this pair to 1.08× for whole-point reuse or 1.30× for prefix reuse. [Full chronological cost](physical-prefix-cost-192.json)

The no-new-faults course completed all 192 starts before the user pause. Closing scores were 102 total, median 3.5 and eight zeros, versus 79, median 2.5 and eight zeros with new fault labels enabled. All original native records or verified point reuses are saved for both learners. [All closing scores and terminal model digest](no_faults-192-summary.json)

## Matched decisions and earlier skills

The [chronological reconstruction](actual-credit.json) reproduced the archived terminal digest after 1,953 updates. Both learners started with the same archive, including older faults. TT597 omitted 281 new immediate or delayed zero labels on its own realized trajectory. On identical incoming shots after the same command prefix, the full learner saved 15 and spoiled six in 111 changed practice decisions. In 14 changed closing decisions it saved one and spoiled three. In the other ten both returned the ball. Later balls can differ even when both returns are legal.

On the closing 24 the full learner won four whole-streak comparisons, lost ten and tied ten. The paired width-stratified 95% bootstrap interval for the median difference was −3 to +1 conditional on the realized history. The learners updated across starts. These comparisons do not establish a general advantage for omitting fault labels.

[Native signed replay](signed-direct-credit.json.gz) independently reissued both sides of two closing examples, with clearance checks. At release 5696, using new fault labels changed a 1 into an 11. At 6220 it changed a 6 into a 2. Only the matched decision in each pair has the same arrival. The longer downstream trajectories cannot be treated as repeated matched observations.

The [frozen endpoint check](older-comparison.json) used the same twelve earlier starts as TT595. The endpoint without new fault labels earned 62 returns with median 4. The full endpoint earned 94 with median 6.5. TT553 earned 161 with median 9. All three had zero immediate faults. Six of 17 points reused verified identical frozen decisions from a previously run physical point. The other eleven ran afresh. These selected starts measure regression on earlier games.

Reproduce from the repository root with `PYTHONPATH=.:src`, one BLAS/OpenMP thread, EGL and an available CPU. Several prior protocols pin absolute source paths under `/workspace/Fly-Connectome-m1b`. This workspace uses a symlink to the checkout and preserves the original hashes. The [DeepMind rally data](https://github.com/google-deepmind/competitive_robot_table_tennis/blob/54cf18e41a8f134d98ad38710001ed50aabb8ebc/rallies.json) are cached at `/workspace/.cache/tt-data/deepmind-54cf18e-rallies.json` with the digest from TT25.

```bash
python -m scripts.experimental.tt597_actual_credit report
python -m scripts.experimental.tt597_actual_credit sign --core 0
python -m scripts.experimental.tt597_retained_credit run --core 0
python -m scripts.experimental.tt597_retained_credit report
```
