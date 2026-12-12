# What could a different approach recover?

Using the public TT670 preparation model, replay the unmodified approach and 16 signed changes on every opening, including existing successes. Keep the TT655 finish with its own encoder feedback. These are nominal lessons for practice. The model starts with the previously issued TT553 commands and sees the original optical handoff at +10. A live controller can change both.

| Historical openings | Drive model / actual | Labels matched | Mixed outcomes | Recoverable misses | Hindsight ceiling |
|---|---:|---:|---:|---:|---:|
| TT719 first 48 | 37 / 38 | 47 | 32 | 8 of 11 | 45 |
| TT712 both courses, 48 | 37 / 38 | 47 | 36 | 10 of 11 | 47 |

All ten old TT720 arrays agreed. Total 1,632 trials in 61.7 worker CPU seconds after setup. The best constant movement differed across groups. [TT725](../tt725_early_choice/README.md) and [TT726](../tt726_safe_mixture/README.md) test what can be learned.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt724_opening_lessons.py)

```bash
python -m scripts.experimental.tt724_opening_lessons run
```
