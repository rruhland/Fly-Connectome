# CL513 · Could perfect selection fix the sensitivity?

[Plan](PROTOCOL.md) · [Crossed trial and scoring](../../scripts/continual/shift_support.py) · [Evidence](results.json) · [Tests](../../tests/test_rolling_teacher.py)

We tested all 2,592 [CL511](../cl511_rolling_teacher/README.md) original-cue proposals at each of three initial heights, including movements that lost on the original shot. The original traces, elite indices and stable solutions were identical. Each case has its own population. The stored columns are original, −1 mm and +1 mm. Pair counts use original with lower, original with higher, then lower with higher.

* Nine terminal failures have at least one fixed movement that wins all three trials.
* Just one more, 3489, could be solved with perfect selection within its library. The winning sets contain 1, 8 and 1 paths with no overlaps.
* The other 14 lack a winning movement at one or more heights. On 14177, 110, 0 and 115 of 128 movements contacted the ball, with 46, 0 and 54 legal. On 7250 all three contact counts exceeded 100, with 29, 0 and 50 legal. On 14892 the original shot had no wins but the two shifts shared 86 winning movements.

Stop selection within these libraries. Perfect selection with exact perturbation knowledge added one fully covered case against a threshold of four. This measures proposals sampled around the original motion and optimized mostly for nominal outcomes. New movements and corrections after observing the bounce remain possible. [CL514](../cl514_phase_cost/README.md) isolates the incoming variation.

Use CL510 settings. Run `python -m scripts.continual.native_batch shift_support 0 1 2 3` then `python -m scripts.continual.shift_support`. The initial run failed to serialize arrays. The complete rerun saved lists and passed all checks. Primary, 7,776 scored branches, 168.56 worker CPU seconds in 65.59 seconds elapsed for the successful run. Failed run took another 61.07 seconds elapsed.
