# Earlier outcomes help protect ordinary movements

[Method](protocol.json) · [Outcomes](summary.json) · [Code](../../scripts/experimental/tt907_right_choice.py)

TT823 compares the predicted success rates of two skills near the first optical cue. The old skill earned 61 earlier public awards across TT848 and TT874. TT897 contributed another 17 original and 17 altered outcomes on the same rightward approaches. Compare learning from the 34 paired outcomes alone with including all 61 earlier outcomes. Exclude evidence from the query launch id. Evaluate fixed choices on TT901 nominal grades, excluding TT894 used for training.

| Movement | Earlier outcomes | Use on 74 ordinary | Net, losses | Use on 17 right practice | Net, losses |
|---|---|---:|---|---:|---|
| TT848 | No | 74 | −1, 5 | 17 | +6, 0 |
| TT848 | Yes | 7 | 0, 1 | 12 | +5, 0 |
| TT888 | No | 74 | −2, 5 | 17 | +4, 1 |
| TT888 | Yes | 7 | −1, 2 | 12 | +4, 1 |

On TT848 the prior prevented an opening loss and met the retention and practice thresholds. The combined net gain of five was identical to that with paired data alone. TT888 missed retention. Continue with TT848 in a live historical pilot. These are rehearsal estimates, with the original movement examples fixed and TT901 grades already known. No TT892 data.

Run `python -m scripts.experimental.tt907_right_choice run`.
