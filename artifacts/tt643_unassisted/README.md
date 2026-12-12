# Does the fast training model work on the pupil's own arrivals?

**Yes, given the controls actually issued.** The nominal model caught all 48 arm failures in two complete historical cohorts. It falsely rejected 15 of 278 real returns. On 21 training arrivals where prior TT634 interventions had different outcomes, it ranked the successful finish above the failed finish in all 42 paired comparisons. Each such arrival contributes two comparisons.

| TT553 historical course | Real successes identified | Faults identified | Balanced accuracy |
|---|---:|---:|---:|
| TT568 practice | 115/124 | 24/24 | 96.4% |
| TT571 transfer | 148/154 | 24/24 | 98.1% |

All 32,684 actions recomputed exactly from public observations under native TT478 play. Every event prefix through point termination matched. Across the 48 completed streaks all 326 genuine offers yielded the 24 earlier and one current encoder, tracking reference and optical samples needed at the cue plus ten. Prefix acquisition took 444.5 CPU seconds, nominal checks about 17.4 seconds. All earlier TT634 comparisons used the original pupil preparation. An opponent miss preserves the arm count and a new serve earns no credit.

The saved public samples after the decision and actual subsequent motor commands are for retrospective training and checks only. A live intervention can change those later commands. The held cohort is historical development material, disjoint by release from practice. It is not a prospective qualification.

[Protocol](protocol.json) · [Results](summary.json) · [Replay and grader](../../scripts/experimental/tt643_unassisted.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt643_unassisted "$i" & done
wait
python -m scripts.experimental.tt643_report
```
