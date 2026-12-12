# A public placement signal for the next shot

**Track how deep and central the ball is when it reaches the opponent.** Save the last visible outgoing ball position on the far side before a visible reversal. Subtract the absolute lateral offset from the depth, in metres. This can be computed after the arm plays its movement using public camera estimates. It cannot be used to choose that same movement during play.

On each matched approach, compare the measured placement on legal arm returns with different following outcomes. The table reports the proportion correctly ordered, averaging each mixed group equally. TT582 has four correlated groups per original shot. The TT573 material excludes all TT582 roots and releases. The last check uses a third set of 24 previously recorded openings with four controllers per start.

| Set | Legal, answered | Mixed groups | Central alone | Deep alone | Depth minus absolute offset |
|---|---:|---:|---:|---:|---:|
| TT582 discovery | 256 | 43 | 65.1% | 74.4% | 72.1% |
| TT573 other paired actions | 149 | 18 | 68.4% | 66.3% | 84.6% |
| TT659 and earlier controls | 72 | 10 | 64.2% | 68.3% | 66.7% |

An independent Astra review found the first two comparisons before this audit. On the last set, among 20 openings with at least two eligible options, retrospectively taking the highest and lowest scores gave 16 vs 13 next returns. This is an association. The arm does not know the result before issuing its commands.

The TT641 model's best postbounce crossing gave the correct order on 61 of 77 pairs differing in optical placement by more than 5 cm where both movements were modeled legal. These comparisons use the actual command tapes and reconstruct each policy's own body history through +10. Model accuracy here supports testing a training objective, with independent validation required. Legal winners retain credit and have no hypothetical following return. There were no missing optical readings among the included answered movements. The audit took 5.4 CPU seconds.

[Protocol](protocol.json) · [Pair data](summary.json) · [Measurement](../../scripts/experimental/tt664_setup_credit.py)

```bash
python -m scripts.experimental.tt664_setup_credit report
```
