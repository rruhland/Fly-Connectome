# CL1092 · Consecutive hits tended to leave more upward travel at the first strike

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/travel_pairs.py) · [Grouping](../../scripts/continual/travel_pairs.cjs) · [Results](results.json)

Recomputed all 2,333 [CL1090](../cl1090_cycle_reach/README.md) movements with an active second collision. Merging identical references up to and including the final command before that impact left 484 distinct prefixes. A viable prefix had at least one tested continuation with an active third. Remaining travel sums how many counts each pitch axis could still move upward before running into its local or absolute limit. This uses command positions. Actual paddle speed includes delayed movement, vibration and flex.

All eight releases with a pair had higher median remaining travel on viable prefixes. Restricting to comparisons within 20 mm/s second speed, 5 mm second rise and 20 ms second impact time left seven comparable releases. Each still favored greater travel by a median of 24–69 counts. 166 of 197 matched comparisons favored greater travel, 11 tied and 20 favored less. Comparisons overlap and are dependent.

**More travel alone was insufficient.** Maximizing remaining travel selected a viable prefix on only four of eight releases even granting favorable ties. Maximizing speed reached three and maximizing rise reached two. Uncontrolled differences include horizontal velocity and where on the paddle the ball collided. Some prefixes have many more tested continuations than others. No causal inference or claim of generalization. Test the endpoint in actual closed-loop play and count lost wins.

Run `python -m scripts.continual.travel_pairs` in the CL1086 environment. 45.40 CPU seconds including Node.
