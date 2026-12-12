# Adding examples to the original stroke model

[Protocol](protocol.json) · [Grades](summary.json) · [Code](../../scripts/experimental/tt896_right_insertion.py)

After TT895 failed to teach a separate right movement, try adding its 14 examples directly to the 960 earlier ones in each of the three local regressions. Keep the representations, regression settings, timing and late adjustments. Each new example is a real right-side demonstration. Add it once to each regressor. Compare seven repairs alone, seven demonstrations on previous wins alone, all fourteen, and a rotation of the movement labels.

On the 17 ordinary TT894 right cues in nominal rehearsal, the original matched 15 actual results. Two slow shots were excluded.

| Examples added | Legal | Saves | Net change |
|---|---:|---:|---:|
| None | 8 | 0 | 0 |
| Repairs | 10 | 4 | 2 |
| Earlier wins | 10 | 4 | 2 |
| Both | 12 | 5 | 4 |
| Rotated labels | 10 | 3 | 2 |

Only both passed the rehearsal threshold. All five modeled rescues were real original misses. This is evidence to test under native feedback. The rotated control's two net gains suggest some benefit might come from changing neighborhood composition alone.

Run `python -m scripts.experimental.tt896_right_insertion run`. About 5.6 CPU seconds.
