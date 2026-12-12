# Acquire lessons on the previously underrepresented oblique receipts

**The training search found 189 legal finishes on 217 TT678 receipts with fast lateral motion.** Of those 189, 162 yielded a predicted deep central setup. The earlier direct controller achieved 154 and 83 respectively. These are hindsight results in the isolated training model on actual pupil observations. They establish a possible teaching set.

| On all 217 oblique receipts | Legal | Good setup | Legal in all three conditions | Good in all three |
|---|---:|---:|---:|---:|
| Direct TT655 | 154 | 83 | 134 | 65 |
| Acquired movement | 189 | 162 | 176 | 147 |

Each search starts with TT655 at +10 and eight opposing pairs of full movements sampled from the local teacher residual covariance. Try three more pairs from the same distribution or six combinations with the pupil's actual movement. Recheck the original and top three other drives under two TT38 perturbations of the independent ball estimate. Prefer reliability, then placement, then lower cost. A changed movement must preserve original legality and the number of successful ball estimates. Every tried movement is retained as a deterministic proposal or recorded target with its grade.

## Pilot and cost

Take up to two receipts per parent, 64 total from 34 parents. Both equal-budget variants raised legal count from 52 to 61 and good setup from 26 to 52. The extra opposing pairs yielded 57 robust returns, the pupil mixture 56, versus 42 originally. There is no evidence that adding the actual movements helped, so we continued only the earlier teacher distribution on the remaining 153 cases. Shared trials were computed once. Total cost was 115.4 CPU seconds for 7,253 modeled attempts including both pilot arms. No qualification games.

[Protocol](protocol.json) · [Pilot](pilot.json) · [Full result](rest.json) · [Implementation](../../scripts/experimental/tt680_oblique_lessons.py)

```bash
m=scripts.experimental.tt680_oblique_lessons
for phase in pilot rest; do
  for i in 0 1 2 3; do python -m "$m" "$phase" "$i" & done
  wait
  python -m "$m" report "$phase"
done
```
