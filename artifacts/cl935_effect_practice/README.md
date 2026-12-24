# CL935 · Very few stable corrections near the original stroke

[Protocol](PROTOCOL.md) · [Movement and memory](../../scripts/continual/effect_practice.py) · [Native practice](../../scripts/continual/effect_practice_trials.py) · [Scoring](../../scripts/continual/effect_practice_score.py) · [Results](results.json) · [Tests](../../tests/test_effect_practice.py)

Use all 66 CL919 warnings on two inspected panels. Project proposed position, angle, speed and timing changes onto five joints through the local differential of the acquired TT1065 body. Rotate assignments of the same changes by two joints as a control. Each family has 48 proposals beyond the original. Test all nominal legal tapes again with ±1 mm incoming height. A stable rescue wins at all three heights.

| Panel and perturbation | Original losses | Any touch | Any legal | Any stable |
|---|---:|---:|---:|---:|
| CL909 projected | 19 | 11 | 1 | 1 |
| CL909 rotated | 19 | 13 | 0 | 0 |
| CL914 projected | 19 | 9 | 4 | 1 |
| CL914 rotated | 19 | 10 | 2 | 1 |

Even combining the families only 23 losses offered a contact, five a legal alternative and two a stable rescue. No single projected change stably rescued more than one launch per panel. No single change had positive net nominal gain on either panel.

A separate test makes one choice per CL914 arrival using the cue, predicted offset and payoffs of prior practice attempts only. Initial practice is CL909. Carrying, freezing or rotating the practice left all 31 choices unchanged with 12 legal and 10 stable. Cold changed three, winning 11 and eight stable. Shuffled labels changed five, winning 11 and nine stable. Repeated practice across all actions supplies more feedback than live play. Reject this correction family. [CL936](../cl936_motion_search/README.md) varies preparation time and the search.

Run `python -m scripts.continual.native_batch effect_practice_trials 0 1 2 3` and `python -m scripts.continual.effect_practice_score`. Recorded CPU 143.03 s.
