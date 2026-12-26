# CL1506 · A fault changed the next stroke, and a win could undo it

[Protocol](PROTOCOL.md) · [Recall and attribution](../../scripts/continual/lesson_identity_recall.py) · [Public memory](../../scripts/continual/lesson_identity.py) · [Results and choices](results.json) · [Tests](../../tests/test_lesson_identity_recall.py)

**The chosen award helped. Judging the award by shot difficulty added no demonstrated benefit.** On 118 archived opportunities, retrieving the preferred stroke of the more probable racket earned 59 legal replies, versus 47 frozen, 54 always using the second stroke and 53 using a simple confidence count. Ignoring the incoming forecast when interpreting the award earned the same 59. Exchanging earlier outcomes across shots also earned 59. Measured reversals increased by a third over frozen. Keep this diagnostic out of the live player.

## A single lesson between different openings

[CL1504](../cl1504_lesson_identity/README.md) showed that a tiny practice margin could make one stroke unreachable when maximizing expected awards. This follow-up uses [CL1497](../cl1497_optical_action/README.md)'s choice of the preferred stroke of the more probable racket, breaking ties toward stock. Both kinds of misidentification now have the same cost. Keep CL1504's paired practice, posterior, transition and exposure unchanged. This contrast was registered after seeing that structural failure on these same histories.

Force each source stroke in turn on each response, reset to equal odds, reveal only that stroke's public award and choose on the next different opening under the same response. Fifteen pairs of openings share 16 distinct launches. The 60 probes test a single observation, with no accumulation across pairs.

| Second stroke | After a win | After a fault | Total / 60 | Stable / 60 | Frozen total | Frozen stable |
|---|---:|---:|---:|---:|---:|---:|
| CL1493 alternative | 27/32 | 10/28 | 37 | 26 | 30 | 26 |
| CL1498 expanded | 29/36 | 16/24 | 45 | 27 | 30 | 26 |

All three updating rules made identical decisions in these probes. Every source win selected original and every fault selected the second stroke. The observed gains over frozen, eight saved and one lost with alternative and 15 saved with none lost using expanded, came entirely after faults. The conditional estimate's lower Brier error in CL1504 changed no decision here.

In a retrospective count, 25 of 30 opening and movement pairs earned a win only on stock, **three only on the weaker racket**, and two on both. A successful compensation could be evidence for the weaker response. The three reversals occurred with the second stroke on 14600, 9131 and 11479. With expanded, 22 favored stock, none favored weaker, seven won on both and one failed on both. The [tests](../../tests/test_lesson_identity_recall.py) reconstruct these counts. Only the grader has access to both bits.

## Decisions with memory

Use the 59 later cues twice, once each direction with changes before games 12 and 20. The 34 earlier examples from eight launch groups supply paired practice session awards for both original and alternative. The player sees the public camera forecast and only the actual chosen award. Each direct joint movement is a [CL1493](../cl1493_interactive_credit/README.md) archived native intervention on the same onset, including later shots that would not necessarily occur after the newly selected action. Compare nominal awards, stability through ±1 mm, and openings alone from an independent reset. No fresh table starts or online motor training.

| Rule | Second chosen | Stock first / 59 | Weaker first / 59 | Total | Stable | Openings / 32 | Only openings / 32 | Conditional saved / lost | Net excluding best launch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conditional | 54 | 34 | 25 | 59 | 46 | 19 | 20 | — | — |
| Global | 58 | 34 | 25 | 59 | 46 | 19 | 20 | 0 / 0 | 0 |
| Exchanged | 57 | 34 | 25 | 59 | 46 | 19 | 18 | 0 / 0 | 0 |
| Frozen, original or wins alone | 0 | 29 | 18 | 47 | 43 | 16 | 16 | 13 / 1 | +8 |
| Faults alone | 114 | 32 | 23 | 55 | 36 | 18 | 18 | 7 / 3 | +2 |
| Reset each opening | 40 | 32 | 24 | 56 | 48 | 16 | 16 | 4 / 1 | +2 |
| CL1493 confidence | 62 | 32 | 21 | 53 | 42 | 16 | 17 | 10 / 4 | +3 |
| Fixed second | 118 | 31 | 23 | 54 | 34 | 18 | 18 | 8 / 3 | +3 |

The conditional player displaced one frozen win, the first restored stock opening at 11479. It won the first shot of each block 1/0/0 stock first and 0/1/0 weaker first, first five 4/2/4 and 0/5/1, full blocks 17/6/11 and 5/18/2. Block sizes were 22, 23 and 14. The perfect-session diagnostic and the better movement on each shot both gave 63 nominal. At all heights the corresponding scores were 48 and 49.

Replace the second movement with the [CL1498](../cl1498_impact_speed/README.md) expanded stroke, without fitting its award likelihood or value. Conditional scored 63 with 46 stable, compared with 64 and 46 global, 65 and 47 exchanged, 55 and 29 always expanded, 47 and 43 frozen. Against frozen it saved 17, displaced one and kept +12 excluding its best launch. Against global it saved one and displaced two. Perfect session knowledge gave 66 and 48, versus 66 and 49 best per shot. This substitution reuses all launches. It tests transfer between two closely related motors on the same task.

## What the most recent bit caused

For each of the 116 successive decisions in the full conditional histories, hold the prior and earlier observations fixed. Remove only the immediately preceding award but still allow the same probability of switching. Compare actual next movement hashes and awards. Then substitute only the global likelihood for that last update. These one-step changes differ from carrying a separate global history.

| Stroke set and intervention | Changed movements | Saved by actual update | Displaced | Stable net |
|---|---:|---:|---:|---:|
| Alternative, omit fault | 9 | 2 | 0 | +2 |
| Alternative, omit win | 8 | 0 | 2 | 0 |
| Alternative, use global | 5 | 0 | 1 | 0 |
| Expanded, omit fault | 11 | 2 | 0 | +1 |
| Expanded, omit win | 10 | 0 | 1 | 0 |
| Expanded, use global | 7 | 0 | 2 | 0 |

Both primary saves were on the same weaker-response launch, 12352. The opening fault raised estimated probability of the weaker racket from .332 to .809. On leg 1 the second stroke won. This lowered the probability from .747 to .324, causing a switch back to original and a loss on leg 2. The second stroke would have won. That fault raised the probability from .359 to .551 and the second stroke won on leg 3. The other displaced win followed success on 3489 leg 5. None of the 30 transitions between launches gained a primary award through this last bit alone. With expanded there was one such nominal save after a fault on 3081 leg 4, at the 4491 opening. It failed the all-height check.

The primary comparison raised mean issued turns from .88 to 1.08 and measured turns from 3.90 to 5.19. Jerk per speed rose from 445 to 458 and 694 to 747 s⁻² on matched windows. Expanded has no matched movement window against original. The transfer, one-lesson gain over global, trimmed gain and motion gates failed. Further testing should isolate a public observation that can distinguish a successful compensation from a restored ordinary racket, especially on equal or reversed award pairs. These observations cannot establish streaks or new-skill acquisition.

## Reproduce

Retain CL1504's saved results, which pin its unchanged scorer and sources. Generate in a disposable checkout with only this directory's results.json absent. Use one numerical thread. Result assembly used .380 CPU seconds, .44 including serialization and shutdown. Seven tests took 1.57 CPU seconds with interpreter startup. Native costs were paid in the earlier studies. No hardware, live player or sealed evaluation changed.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.lesson_identity_recall
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lesson_identity_recall.py
```
