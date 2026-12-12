# Does the teacher set up an easier next shot?

**Yes on average in this exercise, with a smaller gain than required.** Coaching one stroke led to eight more legal follow-ups across 128 branches. Eleven of the 32 games improved across their four draws, eight worsened and thirteen tied. The next stroke was always played by TT553 alone.

| First stroke | Legal | TT478 replies | TT553 next legal | TT553 next faults | Mean absolute landing width | Mean absolute lateral speed on next bounce |
|---|---:|---:|---:|---:|---:|---:|
| TT553 | 128 | 128 | 106 | 22 | 18.0 cm | 0.452 m/s |
| TT476 teacher | 128 | 127 | 114 | 13 | 6.3 cm | 0.262 m/s |

The opponent missed one coached shot. The arm keeps that legal return. There was no next shot before the point ended, so the miss adds no return or arm fault. On the 127 draws where both arms received a reply, the comparison was 105 vs 114. The teacher reduced the first stroke's landing width and changed the incoming ball as well as the posture from which TT553 recovered. The design estimates the joint effect. The initial analysis indexed landings from the serve. The corrected report takes the first legal near landing after the measured paddle contact. Counts were unchanged.

We used [TT582](../tt582_robust_downstream/README.md)'s 32 prior situations selected for paid TT553 and side-minus strokes, each with four common opponent request seeds. The exact prefix and live public observation were restored. TT476 supplied up to 20 signed commands, until visible departure if earlier, while TT553 kept observing. Each coached motion was used only on its original input. All four initial contact and landing records matched within each group. Recomputing stock draw zero reproduced every archived signed suffix through the assessed return and the corresponding native events. The physical opponent reacted to the changed ball. It returned 127 distinct arrivals, 43 left, 54 middle and 30 right at bounce using ±7.5 cm bands. Lateral bounce range narrowed from −34.5 to +40.8 cm to −30.1 to +23.7 cm. This sample cannot establish coverage of the full workspace.

The gate required ten extra returns and a difference of six between improved and worsened roots. The observed differences were eight and three. All 30 changed outcomes reproduced from launch on an independent court with matching native events, placements and CAD checks over 12,569 controls. First stroke preparation and prefixes cost 218.9 CPU seconds, baseline checks 73.6, continuations 284.4 and signed checks 183.9. These are training interventions. No fresh qualification starts. See [TT704](../tt704_next_coach/README.md) for the reverse intervention.

[Protocol](protocol.json) · [Results](summary.json) · [Verification](signed.json) · [Intervention](../../scripts/experimental/tt703_teacher_setup.py) · [Analysis](../../scripts/experimental/tt703_report.py)

```bash
m=scripts.experimental.tt703_teacher_setup
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m scripts.experimental.tt703_report
m=scripts.experimental.tt703_signed
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
