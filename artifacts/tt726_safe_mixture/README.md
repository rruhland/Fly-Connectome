# Average the motor changes before issuing a command

Use exponential weights over the TT724 actions. After executing a single averaged adjustment in rehearsal give each component +1 for a rescue and −2 for a loss against unchanged drive using the paired teacher results. Neither later observations nor teacher feedback from that shot enter the current movement. Both historical panels were previously inspected.

| Policy | Earlier 48 | Later 48 | Later saves / losses |
|---|---:|---:|---:|
| Drive | 37 | 37 | 0 / 0 |
| Carry | 41 | 41 | 4 / 0 |
| Reset at boundary | 41 | 43 | 6 / 0 |
| Freeze after earlier practice | 42 | 42 | 6 / 1 |
| Rewards for gains alone | 37 | 40 | 5 / 2 |
| Opposite adjustment | 36 | 35 | 3 / 5 |
| Freeze after both panels | 43 | 42 | 5 / 0 |

The endpoint kept all earlier ordinary successes. Carried and reset learners each earned 22 of the first 24 later openings. No acceleration demonstrated. Rehearsal took 32.3 CPU seconds. The endpoint earned a [separate physical test](../tt727_mixture_openings/README.md).

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt726_safe_mixture.py)

```bash
python -m scripts.experimental.tt726_safe_mixture run
```
