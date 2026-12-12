# Does a teacher's change carry over to the nearest earlier success?

Use the 18 matched [TT793](../tt793_matched_lessons/README.md) shots. Each teacher residual is the demonstrated drive minus the ordinary learner drive on the same approach. Add the indicated correction during preparation. Recompute the ordinary finish at +10 using the resulting posture before adding the rest of the correction. Rehearsal uses archived optical inputs and propagated encoders. The original grade matched 16/18 physical results.

| Supplied correction | Legal on nine original faults | Legal on nine wins | Gained | Lost |
|---|---:|---:|---:|---:|
| None | 2 | 9 | 0 | 0 |
| Own teacher residual | 9 | 9 | 7 | 0 |
| Half own | 7 | 9 | 5 | 0 |
| Half residual from matched partner | 4 | 7 | 4 | 4 |
| Half difference of own and partner residuals | 5 | 9 | 3 | 0 |
| Half nearest earlier TT778 rescue | 9 | 7 | 7 | 2 |
| Half mean of earlier rescues | 5 | 9 | 3 | 0 |

Stop both transfer candidates. Within the same game, finding the closest incoming sight at +10 did not identify a reusable correction. The median cosine similarity between the paired corrections was −0.044. The nearest earlier repair from TT778 made all nine selected fault approaches in rehearsal but spoiled two successes. It missed the required zero losses. Both prior-based comparisons use all 13 earlier TT778 rescues. The other correction arms involve hindsight. Neither these selected outcomes nor the rehearsal can establish a live policy's reliability.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt796_lesson_crossover.py). Run `python -m scripts.experimental.tt796_lesson_crossover run`. Preparation and rehearsal used 6.1 CPU seconds.
