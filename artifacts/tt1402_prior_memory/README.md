# Learning which old strokes to keep

**Earlier outcomes protected all three lost TT1400 wins** on matched historical pairs. That result motivated [complete game tests](../tt1404_protected_audit/README.md). The rule was designed after seeing TT1400, so this is development evidence.

| Matched cases | Prior | Fixed block | Recall earlier outcomes |
|---|---:|---:|---:|
| TT1389 | 4/18 | 8/18 | 8/18 |
| TT1397 | 0/7 | 2/7 | 2/7 |
| TT1401 | 3/7 | 0/7 | 3/7 |

The [memory](../tt1403_protected_games/memory.npz) stores six optical components, five joint angles and the public legal award or fault for 3,177 earlier decisions from TT905 and TT994 plus the original seven TT1303 practice attempts. Current body and optical measurements at swing onset index the five nearest recorded examples after scaling. Use the incumbent when at least three neighbors were successful. Otherwise allow the specialized block for an eligible approach. This estimates whether the prior stroke is reliable. It does not estimate the value of a replacement.

The paired screen excludes training records from the same launch. Launch identifiers serve only for checking splits, and the deployed memory file contains no identifiers. The five recovered TT1389 misses fell to four while the displaced win was restored. Six of seven earlier gains remained across TT1389 and TT1397. On TT1401 the rule attempted no block on the seven original differences. Preserving the openings exposes more opportunities in live play.

A separate [sequential action comparison](../tt1421_stroke_reuse/README.md) used only outcomes of actions actually chosen on paired historical records. With seven gated evaluation cases it found no advantage for continued updates over frozen or cold selection.

[Method](protocol.json) · [Nearest outcomes](summary.json) · [Source](../../scripts/experimental/tt1402_prior_memory.py)
