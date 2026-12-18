# CL463 · Changing decisions through experience did not lift the median

[Plan](PROTOCOL.md) · [Memory](../../scripts/continual/reply_value.py) · [Scorer](../../scripts/continual/reply_value_score.py) · [Results](results.json) · [Tests](../../tests/test_reply_value.py)

Use 221 prior opportunities from CL405 fixed and CL459 to warm an outcome memory. At each new camera cue, average rewards with a Gaussian kernel in six forecast coordinates. Choose the directional query with the largest advantage over the local average, shrinking each toward zero with one extra observation. Keep the original CL405 joint readout. When the arm succeeds, append one. A subsequent failure reduces that previous score to half and adds zero for the new action. Immediate credit leaves the previous score intact. The current action only becomes an example after its outcome. The last unresolved failure is consumed at the next start. All measurements are made on previously studied launches disjoint from warm and demonstration data, using twelve CL407 and twelve CL428 openings. Different historical policies have seen these cards. The historical motor still uses an assisted cue and recovery and commits to its movement at the cue.

| Memory | Total | Median | Zeros | Best | Won second | First / second 12 | Negative / neutral / positive choices |
|---|---:|---:|---:|---:|---:|---|---|
| Two outcomes online | 53 | 2 | 4 | 5 | 17 | 33 / 20 | 26 / 33 / 18 |
| Two outcomes frozen | 60 | 2 | 4 | 11 | 18 | 39 / 21 | 25 / 41 / 18 |
| Immediate online | 52 | 2 | 3 | 5 | 16 | 27 / 25 | 5 / 41 / 30 |
| Always negative | 54 | 2 | 5 | 8 | 17 | 34 / 20 | 78 / 0 / 0 |

**Reject this credit rule.** The two-outcome online policy consumed 53 wins and 23 failures. With the same public inputs it made 18 choices that differed from frozen and 17 that differed from restarting memory each game. The omission checks in results.json cover only requests where one of these ablations changed the decision. Independent native games first issued different commands in 14 starts against frozen. Three streaks lengthened, two shortened and nine diverged in motion without changing the total. Opening wins stayed the same. On launch 3489 an 11 became two, outweighing the net two extra returns elsewhere. One matched loss dominates this comparison, so the effect on long streaks remains uncertain. Immediate credit saved an opening the two-outcome version lost. Do not promote the online model or retune the kernel.

All 96 complete games were independently reissued from public histories and replayed through native physics, including events, placements and scores. No restarts. Online received 53/53 legal replies, with 36 multi-axis changes and 18 back-to-back changes by the CL349 definition. The four arms share launches and trajectory prefixes. No independent confirmation of 99% reliability. Online policy p99 .84 ms, max 14 ms over 8,494 calls. Full rendering loop p99 43.61 ms with 1,305 missed 16.67 ms deadlines. This is a development panel.

Use the CL405 environment. The allocation is already pinned. To reconstruct it run `python -m scripts.continual.reply_value allocate`. Run `python -m scripts.continual.native_batch reply_value 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.reply_value_score`. Primary, 1,245.18 worker CPU seconds and 245.86 plus 165.07 elapsed, excluding scoring.
