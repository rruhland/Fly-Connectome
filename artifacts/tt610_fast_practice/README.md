# How far can a practice trial be shortened?

**Use the short live grader for training screens. Keep full live play for every promoted action.** Stopping at the target award and holding the reference after visible departure preserved 80/80 target scores. All 79 touched trials issued the exact original commands through contact. The alternative with cached camera estimates matched the same scores but changed commands on 39/79 contacts. It saved a factor of 1.58 against the live short version, below the required twofold improvement. Do not treat cached trials as actual learner play.

| Method | Target scores matched | Same commands through touch | Suffix CPU seconds |
|---|---:|---:|---:|
| Prior full TT573 runs including following play | reference | reference | 106.25 |
| Short live camera | 80/80 | 79/79 | 51.67 |
| Short with prior unmodified optical trace | 80/80 | 40/79 | 32.78 |

The full cost comes from archive receipts on a prior run. The two shortened times come from paired new runs. Shared physical prefixes added 37.05 CPU seconds for the 16 cases in this run. The short grader deliberately omits the next playable ball and cannot measure retention, reply rate, clearance after the target, or subsequent streak length. Costs for the original and new runs may vary by computer. Both short versions retained native contacts and the reactive opponent through the award.

From 32 ordinary TT573 parents, take eight per width by a fixed hash and reissue zero and four previously measured direct corrections. Compare with the archived grade on each exact incoming flight. There were 63 legal returns and 17 faults. Hold the last reference on a visible exit or after 26 controls. Stop at the first target award or referee ending, counting an unresolved trial separately. For the cached variant the incoming optical estimates are taken from the original unmodified public trajectory at the corresponding controls. The encoders, servo reference and controller still evolve in the new physical attempt.

Across all 768 nonzero TT573 trials, the first ten camera estimates equaled the original arm's on that approach. The common comparison interval ends at the earlier touch, using up to 23 observations for missing touches. In 394 pairs equality lasted through that entire interval. In 750 pairs it held until at least two controls before the end. Signal changes late in a stroke can therefore be hidden by a binary outcome comparison.

[Protocol](protocol.json) · [Results](summary.json) · [Short live grader](../../scripts/experimental/tt610_fast_practice.py) · [Scoring and full archive comparison](../../scripts/experimental/tt610_report.py)

```bash
python -m scripts.experimental.tt610_fast_practice design
for i in 0 1 2; do python -m scripts.experimental.tt610_fast_practice run --part "$i" & done
wait
python -m scripts.experimental.tt610_report
```
