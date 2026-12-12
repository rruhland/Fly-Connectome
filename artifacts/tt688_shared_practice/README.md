# Can multiple earlier shots teach a common correction?

**Stop at the first practice block.** Out of 36 TT655 faults, the 32 changes could rescue 20 if we supplied the best answer individually. Only five faults had a rescue that also helped on two other parent games and preserved every success in the optical neighborhood. Requiring twelve such opportunities prevented a second-block run.

| Previous examples used | Active / 116 | Possible rescues | Gains | Losses | Legal / 116 |
|---|---:|---:|---:|---:|---:|
| Unmodified TT655 | 0 | 0 | 0 | 0 | 80 |
| Optical neighbors | 48 | 5 | 1 | 3 | 78 |
| Optical and initial command neighbors | 38 | 3 | 2 | 3 | 79 |
| Shuffled neighborhoods | 54 | 3 | 2 | 1 | 81 |
| Single nearest optical observation | 26 | 0 | 0 | 2 | 78 |

Take 16 directions and their opposites on the four principal modes of earlier TT476 drive deviations. Rehearse each on every real archived arrival from TT686 block A. For each prediction, omit the entire game of origin. Look up the results on twelve neighbors with at most two from a single family. The direct movement can change only when the same correction recovered failures in at least two different families and preserved all paid shots there. Rank by rescues, then placement, then cost. The single-example control requires one rescue. Each held observation enters the summary once per method. No outcome from the omitted game enters its choice.

The table uses 3,828 nominal grades in 58.3 CPU seconds. These scores describe the training model. No fresh starts, native verification or qualification.

[Protocol](protocol.json) · [Results](stage-0.json) · [Decisions](decisions-0.json.gz) · [Implementation](../../scripts/experimental/tt688_shared_practice.py)

```bash
m=scripts.experimental.tt688_shared_practice
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" 0 "$i" & done
wait
python -m "$m" 0
```
