# Can coordinated movements center the contact?

**Stop before fitting.** Shifting the whole finish repaired at most eight of 23 nominal practice faults, below the required 12. Even the best available movement per fault brought the median minimum separation from 79.7 to 75.1 mm, short of the required 10 mm reduction. The median of the paired reductions was 3.9 mm.

Each local affine readout in TT645 maps changes to the estimated ball position into a simultaneous change to every joint target across ten ticks. Test both signs of each position slope with a 5, 7 or 5 cm offset respectively. Keep the actual observed ball fixed in the training model. The original movement scored 125/148. The six shifts scored 123, 127, 123, 123, 120 and 123. Scoring took 20.1 CPU seconds. All 1,036 scores and diagnostics reproduced in a repeat run.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt647_centering.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt647_centering "$i" & done
wait
python -m scripts.experimental.tt647_report
```
