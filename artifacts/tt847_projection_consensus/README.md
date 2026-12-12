# Averaging the movement predictions

Across TT846's 349 historical approaches, use the same live observations to average drive predictions before applying encoder feedback and the normal TT806 finish. At each of eleven instants the three predictions use the original camera representation, projected flight and projected flight with mirrored demonstrations. All weights equal. No action search or future image. Reuse the original TT846 nominal grades as controls. Baseline native outcomes, model results and the overlap of the two projection models' errors were available when designing the study.

| Nominal movement | Legal | Gains | Losses | Lost paid openings |
|---|---:|---:|---:|---:|
| TT806 | 311 | 0 | 0 | 0 |
| Projection only | 330 | 29 | 10 | 1 |
| Projection with reflection | 331 | 31 | 11 | 0 |
| Two projected predictions averaged | 330 | 31 | 12 | 0 |
| All three averaged | **337** | **29** | **3** | **0** |

The trio improved all four panels by 7, 6, 5 and 8 in rehearsal. Seventeen gains were also actual baseline lateral failures. Pairing the projected policies alone did not reduce losses. The experiment cannot isolate the added value of symmetry over simply combining the original and one projected predictor. Advance to [native play](../tt848_lateral_consensus/README.md). Do not read a streak probability from this selected sample.

[Protocol](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt847_projection_consensus.py). Run `python -m scripts.experimental.tt847_projection_consensus run`. Preparation 6.9 CPU seconds plus 28.3 for the two new grades.
