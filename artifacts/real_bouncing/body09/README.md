# Body 09 · Retarget replay with a perturbed encoder

[Protocol](PROTOCOL.md) · [Local analysis](../../../scripts/bouncing/feedback_score.py)

470 existing SO-101 actions had a qualifying triple, including 97 close
actions. Across all five joints each third observation was tested intact,
then perturbed one joint at a time in both directions by 34 ticks. All
errors below are mean absolute degrees from that recorded observation.
The previous-position comparison only substitutes on a flagged reading.

| Subset | Readings | Adjusted | Worse | Raw | Previous | Learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2350 | 46 | 46 | 0 | .11417 | .14411 |
| Perturbed | 4700 | 3295 | 98 | 2.98901 | 1.33110 | 1.33287 |
| Close original | 485 | 0 | 0 | 0 | 0 | 0 |
| Close perturbed | 970 | 970 | 0 | 2.98901 | .09788 | .12546 |

The previous-position fallback edged the learned estimate. A large target
gap can conceal a spike when the reading lands between current position
and target. Larger motions also triggered corrections without synthetic
faults. The original measurements are reference values of unknown accuracy.
The archive has slower sampling than the 30 Hz practice path, a different
movement task and only two readings for context. The close group uses the
unperturbed third reading for evaluation grouping only. No evidence of
hardware recovery during an actual bounce follows from these replays.

Run `python -m scripts.bouncing.feedback_score <path-to-lelab-actions.jsonl>`
from the project. Only aggregates are printed. Keep the input local.
