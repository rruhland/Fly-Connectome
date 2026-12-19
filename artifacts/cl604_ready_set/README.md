# CL604 · Learn a waiting pose from joint travel limits

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/ready_set.py) · [Verifier](../../scripts/continual/ready_set_score.py) · [Evidence](results.json) · [Tests](../../tests/test_range_memory.py)

An independent review by table_turn identified a retrospective cluster of ten complete misses and one fault after contact. Their ordinary public forecast had vertical velocity below −.7 m/s. This statistic informed the design. It is unsuitable as independent evidence of a successful classifier.

A demonstration supplies an interval per joint of possible starting references, using travel limits to the last five commands. Retain intersecting bounds, read the midpoint and update with subsequent wins. Compared to fitting on six low demonstrations alone, adding 48 CL510 successes removed all 21 apparent conflicts with prior wins. The 97 prior wins and eleven steep cases form two subsets of the 140 recorded follow-ups. Steep feasibility allows any saved target of matching pan sign.

| Preparation | Steep reachable, first / second roster | Prior wins outside bounds |
|---|---|---|
| Usual | 1/5 and 0/6 | 0 |
| Usual at first inward sample | 3/5 and 0/6 | 0 |
| Six low demonstrations alone | 5/5 and 5/6 | 21 |
| Frozen mixed practice | 5/5 and 5/6 | 0 |
| Continued mixed practice | 5/5 and 5/6 | 0 |

Ordinary commands and credits are historical. Continued writes did not improve either count. As in CL376, feasible command references need not imply feasible physical motion. [CL605](../cl605_ready_motion/README.md) tested the acquired pose under assistance.

Run `python -m scripts.continual.ready_set_score`. Primary implemented and verified this study. Reported CPU seconds were 3.6.
