# Can feedback make a successful stroke work from a different posture?

**Feedback had a real effect, but missed the promotion criteria.** An oracle supplied a successful finish for the identical incoming ball from the other posture. The TT653 controller recovered 13 of 27 failed absolute-reference transfers and retained 23 of 27 previously legal transfers. The requirements were 14 and 25. Median paired tracking error before contact fell only 1.7%, short of 15%.

| Measured native outcomes | Recovered / 27 | Retained / 27 | Total / 54 |
|---|---:|---:|---:|
| Follow the original absolute references | 0 | 27 | 27 |
| Use reference deviation alone with the learned gain | 4 | 27 | 31 |
| Full measured arm feedback | 13 | 23 | 36 |

Select one successful source stroke per arrival. Include all 27 arrivals with a failed reference transfer and an equal number of other arrivals, one per ball across 24 parent games. The controller adds a bounded correction from deviations in measured joint angles, last movement and reference lag. Relative error uses angles scaled by 0.045 rad and backward increments by 0.018 rad, up to eight controls and strictly before the earliest contact among comparisons. Contact timing is used only in the report.

An independent Sol review suggested the feedback control and the pre-contact check. Native reissue of all source and reference tapes matched their event digests. Reconstructing each feedback command from the saved observations also matched. These 54 short interventions used 157 CPU seconds and do not test memory selection or fresh games.

[Protocol](protocol.json) · [Results](summary.json) · [Controller](../../scripts/experimental/tt654_track_donor.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt654_track_donor "$i" & done
wait
python -m scripts.experimental.tt654_report
```
