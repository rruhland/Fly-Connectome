# CL901 · Remembering the wall helped recognize hidden holds but lost genuine starts

[Protocol](PROTOCOL.md) · [Edge estimate](../../scripts/continual/empty_memory.py) · [Generation](../../scripts/continual/empty_memory_trials.py) · [Scoring](../../scripts/continual/empty_memory_score.py) · [Results](results.json) · [Tests](../../tests/test_empty_memory.py)

**Stop this replacement.** On [CL898](../cl898_active_ready/README.md) releases 89805–07, all five players recognized potential descents in both views. Across 54 candidate observations before 300 ms, the left finger edge was unavailable every time. Neither camera had lost track of the ball at those observations and neither identity check was broken. These are repeated frames and roles from only three releases.

## Fresh visual panel

Remember one empty MJPG side frame before the ball is presented. Estimate the lower boundary of each new object beside the held ball by measuring the change in occupied pixels relative to that frame. Retain both edges, the [CL900](../cl900_support_relock/README.md) warning, continuity and clearance requirements. Compare to an unrelated wall imaged with the same camera, and CL900 alone. No color labels enter the detector. Half of the references are shifted two pixels on each axis to mimic a small camera displacement. These simulations have simplified fingers, static walls and no moving bystanders.

Twelve new seeds each supplied seven offers. Two camera timings, four rolls, grayscale or colored walls and ordinary or gray fingers. The additional [CL816](../cl816_release_identity/README.md) displacement veto changed no decision here.

| Visual test | CL900 | Same room | Other room |
|---|---:|---:|---:|
| Ordinary accepted / 12 | 7 | 6 | 1 |
| Withdrawing hand accepted / 12 | 8 | 5 | 0 |
| Timely / 24 genuine | 11 | 9 | 1 |
| Early / 24 genuine | 0 | 0 | 0 |
| Visible held descents accepted / 24 | 0 | 0 | 0 |
| Hidden holds accepted / 12 | 4 | 0 | 1 |
| Nearby replacements accepted / 12 | 0 | 0 | 0 |
| 30 mm gradual replacements accepted / 12 | 6 | 6 | 0 |

Same-room evidence helped compared with a stale reference. Compared with CL900 it gained two timely releases and displaced four. The six accepted replacements include two newly accepted cases. Substitution tests challenge visual identity and are separate from the supported descents. The unrelated-room control almost never authorized anything. No controller trial, physical change or readiness claim. Recorded Python CPU 132.20 s.

```sh
python -m scripts.continual.native_batch empty_memory_trials 0 1 2 3
python -m scripts.continual.empty_memory_score
```
