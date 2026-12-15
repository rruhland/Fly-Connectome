# CL255 · The nearest failure rule lost more fresh openings than it saved

[Protocol](PROTOCOL.md) · [Roster](../tt2418_cl255_roster/allocation.json) · [Player](../../scripts/continual/serve_games.py) · [Audit](../../scripts/continual/serve_games_score.py) · [Pilot](pilot.json) · [All 16 pairs](results.json)

Sixteen previously unassigned starts from the measured deck, with a reactive TT2260 opponent. Both players use the CL242 frozen joint readout after the opening. Only the choice on an incoming serve varies. No online updates in this comparison. The first four pairs met the prespecified integrity and minimum play criteria, with one immediate failure under substitution. The pilot is included in the 16 pairs.

| Player | Total | Median | Immediate failures | Legal opponent replies | Arm legal after a multi-property change | After two consecutive such changes |
|---|---:|---:|---:|---:|---:|---:|
| Original | 29 | 1.5 | 4 | 29/29 | 12/20 | 5/10 |
| Nearest failure | 27 | 1 | 5 | 27/27 | 11/19 | 5/9 |

The 13 unchanged games matched exactly. The new movement cost the two returns on 10818 and one on 12943. It rescued 9594 for a single return. Removing the largest gain left a deficit of three. Retire the rule. The ten successful substitutions on [the previous starts](../cl254_serve_stream/README.md) gave a misleading estimate of the substitute's reliability. [CL256](../cl256_opening_limits/README.md) measures the remaining opportunity.

Native reissue, public command reconstruction and agreement through the first differing action passed for all 32 games. Each ended in arm failure. All earned shots had an optical cue and a subsequent measurement. The opponent used zero fallback choices. Changes in spin occurred on 11 replies per role. There were 17 and 16 opportunities respectively for consecutive multi-property changes. Few unique responses and shared trajectories preclude a reliability claim. This pilot is ineligible for the online milestone.

Under CL161 settings use python -m scripts.continual.serve_games_score 4 for the full audit. The game generator uses the same argument, with 1 for the first group. Preserve the original allocation and receipts. Completed games and full audit took 326.02 CPU seconds, excluding allocation and the separate four-pair audit.
