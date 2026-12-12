# Live transfer to independent right practice

[Protocol](protocol.json) · [All outcomes](summary.json) · [Source](../../scripts/experimental/tt899_right_generalization.py)

On twelve TT786 historical launches outside TT874 and TT894, play the right practice partner for one full point each. Continue the online timing fit from TT894 in each arm. Add the 14 successful TT893 demonstrations once to each local regression. Use those regressions on an initial camera projection right of 30 cm and the unchanged movement elsewhere. The rotated control has identical input coverage with movement labels shifted cyclically by one. The demonstrations themselves stay fixed in play.

| Controller | First six | Last six | Total | Right legal | Replies |
|---|---:|---:|---:|---:|---:|
| TT848 | 16 | 14 | 30 | 9/19 | 30/30 |
| Insert paired movements | 19 | 31 | **50** | 17/27 | 50/50 |
| Insert rotated labels | 18 | 16 | 34 | 11/20 | 33/34 |

The new player led by 20 versus base. Dropping its largest paired improvement leaves 11. On the first changed stroke the new player rescued three and spoiled one versus base, and likewise versus rotation. No opening win was lost. All arms failed immediately on the first launch. The partner reacted to actual strokes so the later shots differed across arms. This supports movement transfer and gives no fresh streak credit. Keep the [left learner separate](../tt898_bilateral_memory/README.md).

Run `python -m scripts.experimental.tt899_right_generalization paired 3`, also `base 2` and `rotate 2`, then `report`. Saved cost 224 worker CPU seconds.
