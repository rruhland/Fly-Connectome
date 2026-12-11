# Does the direct movement learner benefit from carrying online updates?

**Stop this update.** On 24 historical TT571 starts, carrying memory reduced the median from 4.5 for the frozen version to 2.5. The original demonstration prior with TT553 feedback reached median 5 with only two immediate failures. Its extra 56 training examples and the new online updates failed to improve on it.

| Controller | Total | Median | Immediate failures | Best | TT478 replies |
|---|---:|---:|---:|---:|---:|
| Original TT553 | 154 | 5 | 4 | 23 | 150/154 |
| Demonstration prior | 152 | 5 | 2 | 23 | 152/152 |
| Frozen single target | 154 | 4.5 | 4 | 18 | 153/154 |
| Update, reset per streak | 116 | 3.5 | 4 | 13 | 114/116 |
| Update and carry | 126 | 2.5 | 5 | 17 | 125/126 |

Use the 1,210-stroke TT629 prior, with or without the single-target fit selected after the earlier held pilot. All treatment arms predict fifteen joint references five ticks after the same public cue and blend them with live TT553. The input is ball position and velocity, joint angles, measured change and reference error. A linear associative memory links a normalized input to the signed difference between the issued and simultaneous TT553 command at each joint and tick. The outcome minus the smoothed earlier success rate modulates the association. Future predictions include a bounded adjustment in units of actuator stride. The controller does no simulation or search.

The audit reconstructed every reference, action difference and memory update in all four new arms. Carry made 126 positive and 24 negative updates. It applied adjustments on 149/150 opportunities and changed the scores in 22 games versus stock, winning nine of those comparisons. The strongest carried score was 17 twice. Independent native replay of the first such streak reproduced 1,710 controls with clearance. A legal winner preserved its count across the new serve. All starts completed with arm faults. Carry cost 195.7 CPU seconds.

The prior, frozen and stock versions lost the same two openings at indices 11 and 22, as did both online variants. Neither the amount of movement change nor isolated rescues establish that broad reinforcement along the direction of the issued change transfers.

[Protocol](protocol.json) · [All scores](summary.json) · [Signed replay](witness-10.json.gz) · [Online learner](../../scripts/experimental/tt630_movement_credit.py) · [Audit](../../scripts/experimental/tt630_report.py)

```bash
for k in carry reset frozen prior; do python -m scripts.experimental.tt630_movement_credit "$k" & done
wait
python -m scripts.experimental.tt630_report
python - <<'PY'
from scripts.experimental import tt630_movement_credit as C, tt613_witness as W
with C.context():
    W.verify(10)
PY
```
