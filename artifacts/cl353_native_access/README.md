# CL353 · A local physical search recovered later shots but no altered openings

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/altered_cuts.py) · [Teacher](../../scripts/continual/native_access.py) · [Full arena](../../scripts/continual/access_witness.py) · [Checks](../../scripts/continual/native_access_score.py) · [Results](results.json)

This is a simulation teacher. At the first cue, grant the CL348 motor the future crossing from the public camera. Vary its five joint targets, five rates and deadline. Evaluate up to three batches of 32 perturbations, refitting to the best five outcomes. End after the first successful batch. Stable means legal at nominal and both ±1 mm ball shifts at the cue. Count either side for stability. The search cannot establish infeasibility.

| Inputs | Ordinary frozen legal | Changed frozen legal | Future crossing legal / stable | With search legal / stable | Stable requested / opposite side |
|---|---:|---:|---:|---:|---:|
| Low openings, 12 | 10 | 0 | 2 / 1 | 2 / 1 | 1 / 0 |
| Later rising, 18 | 14 | 6 | 14 / 8 | 17 / 15 | 12 / 6 |
| Later descending, 10 | 6 | 0 | 5 / 3 | 6 / 5 | 4 / 1 |

The first batch found all nine additional stable opportunities. Feedback added none. Later opportunities were 11/14 at 65 and 9/14 at 53. The two sides overlap when a batch contains both. Early stopping limits this comparison. On the later shots, alternating surface and sign coincide, so differences between materials are confounded. Rosters and heights also differ. Median opening crossing height was .969 m against 1.014 rising and 1.139 descending later. Three opening attempts made fixture contact under the original crossing control. Four selected attempts ended at the fixture, two after a hit.

On openings, nine targets exceeded the shoulder bound. Crossing contact median radius was 77 mm, at depth −1.715 m vs −1.695 chosen across all openings, with median normal speed .63 m/s. For the eight openings with any contact the median earliest depth found was −1.688 m. Even with search the selected contacts had median radius 79 mm and speed .52 m/s. Compare .034 m and 1.36 m/s on selected rising shots. These are conditional hit summaries, with different denominators.

**Verification.** Reissued all base commands and reconstructed the proposal sets from earlier results. All 36 opening hit and legal checks matched CL352. All 19 matched changed and 45 ordinary historical comparisons with CL350 matched, including repeated ordinary controls. The fast branch uses a single material and skips displaced trials on nominal losses. In 36 separate split-arena trials of the twelve selected actions, every nominal hit and legal result and every tested stability decision matched. One nominal failure on 7584 became legal with −1 mm in the full arena, a shift skipped on the fast path. Such skipped entries are false placeholders in the raw award arrays. Conditional successes cannot be scored as streaks or online learning.

**Stop.** Only one stable opening at 53 and zero at 65. See [CL354](../cl354_speed_envelope/README.md) for the posture comparison. The teacher used 2,912 fast physical branches. Successful worker processes used 247.87 CPU seconds including capture and arena checks. Under CL161 settings run each of `altered_cuts`, `native_access` and `access_witness` through `python -m scripts.continual.native_batch MODULE 0 1 2 3`, then `python -m scripts.continual.native_access_score` in a scratch checkout.
