# Control 15 · Better command estimates did not improve bouncing

[Protocol and replay measurements](PROTOCOL.md) · [Development](dev.json)
· [Standard](standard.json) · [Loaded](loaded.json) · [Mixed](mixed.json)
· [Evidence selector](../../../scripts/continual/bounce_context.py)

The selector compares action error against the table prior separately
after an unchanged target and after a changed target. At decision time
only the preceding acknowledged movement determines which evidence to
use. The two contexts share all regression statistics. All conditions
use the [Body 10](../body10/README.md) single-axis fallback. The cold
inverse also uses split evidence. Each panel has four new releases.

| Evidence | Standard | Loaded | Mixed | Total | First 1.5 s | 12–20 cm | 6 s cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing pooled | 49 | 51 | 45 | 145 | 47 | 95 | 4 |
| Frozen inverse | 50 | 54 | 47 | 151 | 47 | 95 | 7 |
| Short pooled | 49 | 51 | 45 | 145 | 47 | 95 | 4 |
| Split | 50 | 41 | 44 | 135 | 47 | 87 | 4 |
| Swapped | 50 | 51 | 44 | 145 | 47 | 93 | 4 |
| Cold split | 18 | 15 | 20 | 53 | 45 | 20 | 0 |

**Reject the split selector for practice.** It won one, tied seven and
lost four against existing competition. Three loaded losses of 3, 2 and
5 explain all the difference against swapping the contexts. There were
no wins against the frozen inverse. The table start beat cold on all
12 trials. All warm motors scored identically through 1.5 s. The first
rounded target changed on 11 drops with split and only one with short
pooled compared with the existing method. The earliest split difference
came at exchange 63, 1.6 s after release. The motor changes affected
later impacts even when the first bounce looked the same.

Inverse prediction asks which command preceded an observed movement.
Reducing that error on existing movements did not establish that using
the new coefficients improves the next impact. Keep measuring the
consequences of issued actions at the paddle and on subsequent flights.

## Reproduce

Run `python -m scripts.bouncing.context_score standard loaded mixed`
in the [practice environment](../vision09/README.md). For the development
diagnostic, run practice with `--demo-range`, `--demo-pan` and
`--demo-feedback` separately. Pass those three saved paths to
`python -m scripts.bouncing.motor_report`. Positive advantage favors
the updated inverse over the table's prediction. Each accepted interval
contributes the reduction in absolute command error divided by the sum
of the two errors plus 0.01. The reported sample count covers overlapping
intervals, which are correlated. The diagnostic verifies the recorded
commands first and does not change the active policy.
