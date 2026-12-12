# Does preparation change which strokes the arm can finish?

On 59 historical approaches with two different preparations, the training search found **57 legal finishes after guided preparation vs 54 after the original preparation**. Three of the five outstanding faults became solvable, with zero losses. This reached the advance criterion for a native diagnostic. Guided preparation by itself gave 48 legal finishes vs 49 before the change, gaining five and losing six.

Each pair used the same 11 optical estimates through cue +10. The alternative ten joint controls had been issued in TT634, with encoders and references reconstructed in TT652. We kept the prior 14 observations. For each pair TT666 tried the same first 17 full feedback movements on both postures. The first group already gave the final counts and the same extra successes at indices 0, 115 and 116. Further adaptive trials and selection preserved them. Indices 89 and 112 stayed unresolved. On index 89, TT634 already earned a legal return with each of three direct finishes after guided preparation. The search has limited support.

This used 42.9 CPU seconds in the training evaluator. These are selected outcomes on historical public packets. They cannot establish the performance of an unaided policy.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt667_preparation_authority.py)

```bash
m=scripts.experimental.tt667_preparation_authority
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
