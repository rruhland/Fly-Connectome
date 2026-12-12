# The right movement interferes with ordinary play

[Protocol](protocol.json) · [Grades](summary.json) · [Code](../../scripts/experimental/tt901_right_retention.py)

Nominal rehearsal on each ordinary first cue projected beyond 30 cm to the right. TT872 and TT865 contributed 74 approaches, and TT894 plus the TT899 base provided 34 from right practice. Keep the original camera sequence and propagate each model's own encoder feedback. The unmodified model reproduced 72 and 31 actual labels respectively.

| Models before and after adding right examples | Ordinary legal | Ordinary wins lost | Right practice legal | Practice wins lost |
|---|---:|---:|---:|---:|
| TT848 | 67 → 66 | 5 | 14 → 24 | 1 |
| TT888 | 69 → 67 | 5 | 16 → 23 | 3 |

[TT899](../tt899_right_generalization/README.md) established transfer on right practice. The new movement would spoil too many existing wins on ordinary approaches under either predictor, including a paid opening with TT848. Keep this as a separate learned movement. Stop automatic substitution on every right cue. No TT892 inputs used.

Run `python -m scripts.experimental.tt901_right_retention run`. 30.7 CPU seconds.
