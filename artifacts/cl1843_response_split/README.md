# CL1843 · Earlier fast movement improved prediction and cost four powered lifts

**The useful prediction came from what happened during the stroke.** On repeated and restored setups, retaining just the change learned from active movement reduced two-read joint error from 2.116 to .766 counts on the original films and 1.673 to .842 on changed preparations. Borrowing only earlier Ready estimates gave 2.125 and 1.668. The same active correction accounted for every 45 mm loss of the full learner. Keep the predictor for diagnosis. Leave the player unchanged.

[Plan](PROTOCOL.md) · [Exploratory exchange](EXCHANGE.md) · [Code](../../scripts/continual/response_split.py) · [Results](results.json.gz) · [Tests](../../tests/test_response_split.py) · [Hashes](files.sha256)

## Remove one source at a time

This is a retrospective attribution test on [CL1840](../cl1840_kernel_recall/README.md)'s captured preparations, [48 original offers](../cl1813_repeat_land/README.md) in eight A,A,A,B,B,A histories and [24 varied preparations](../cl1820_context_reuse/README.md) in six A,A,B,A histories. Use the same table-conditioned estimates from Ready. Represent each joint by eight coefficients mapping issued command changes to subsequent encoder increments.

Let R be the current Ready estimate. Each earlier estimate P has a corresponding fast movement fit F from ridge regression toward P. On the same historical movement the full correction F − R equals the preparation correction P − R plus the active correction F − P. Weight each part by the same similarity of its Ready response to the current one. Verify this identity and preserve the original total weight, missing labels, covariance, active updates and joint limits. In particular, previous Ready alone can still use a learned retrieval key and knows which earlier movements provided measurements.

Forecast with ordinary command histories and update from each new encoder sample. Give all histories' learners their earlier lessons only after the corresponding offer in every group. Score mean absolute displacement error in encoder counts, averaging the first five available decisions per launch. The future assumes a held command even if a later command changes. The initial state cannot see future commands. No movements for 181311, 182014 and 182023. Keep all three in film totals. Six- and four-offer histories each start from empty.

## Two reads ahead

All new first attempts tied at 2.202 and 1.632 counts. Familiar includes repeats and returns to A. The four central columns compare estimates on the same public histories. Complete uses another history with exactly the same retrieval weights.

| Panel and window | Available | Current Ready | Full | Earlier Ready only | Active change only | Complete exchange |
|---|---:|---:|---:|---:|---:|---:|
| Original familiar | 31 / 32 | 2.116 | .775 | 2.125 | .766 | 4.202 |
| Original repeats | 23 / 24 | 2.112 | .798 | 2.122 | .789 | 4.345 |
| Original first B | 8 / 8 | 2.080 | 2.284 | 2.226 | 2.143 | 2.086 |
| Original restored | 8 / 8 | 2.127 | .710 | 2.135 | .701 | 3.791 |
| Varied familiar | 11 / 12 | 1.673 | .835 | 1.668 | .842 | 3.341 |
| Varied repeats | 5 / 6 | 1.566 | .783 | 1.553 | .819 | 3.726 |
| Varied first B | 5 / 6 | 1.910 | 1.748 | 2.001 | 1.667 | 3.196 |
| Varied restored | 6 / 6 | 1.761 | .879 | 1.764 | .860 | 3.020 |

The active change passed the prediction screen. It beat current Ready on the familiar arrivals in every history, surviving any single history omission. At the first eligible write the familiar two-read error fell from .965 to .309 and .709 to .351. Across the five decisions the one- and three-read errors fell from .994 / 3.422 to .490 / 1.663 on original, and .828 / 2.397 to .537 / 1.485 on varied. **The first switch to B regressed on original.** The two sets do not establish reliable adaptation to an unseen response.

## Matching the exchange

The original next-history swap left retrieval weight without a measured response on 181306 (.0000013), 182011 (.00467), 182012 (.37280) and 182020 (.000107). The causal complete exchange uses the first cyclic neighbor with all required previous slots measured. It changes donor on just those four offers and preserves every weight. It never inspects the current or a future movement. The separate fixed exchange screens entire histories for coverage **including future availability** and therefore serves only as a retrospective control. Donor indices, zero-based by receiving history, are 2,2,3,4,5,6,7,0 original and 1,2,4,4,0,0 varied. Both kinds of exchange require other arms' records.

Familiar errors on original and varied were 4.377 and 3.500 using the original swap, 4.202 and 3.341 with complete weights and 3.759 and 3.004 with fixed donors. The initially missing weight does not explain the prediction contrast.

## Does the learner play better?

Reissue every film using actor-specific pitch measurements and cumulative lessons, verifying the ordinary issued commands, measured pitch and nominal contacts. Each actor reuses the original images, release, expiry, pan and roll. Its own later camera feedback could change these findings. Historical forecasts and film decisions for current Ready, full and original swap reproduce CL1840 exactly. The additive identity applies to identical measurements. Each actor can learn from a different movement after divergence.

Count consecutive powered lifts starting with the second physical contact. Each requires upward blade speed above 50 mm/s and 45 or 50 mm rise. Floors sum each offer's minimum over 13 timing shifts spanning ±10 ms at fixed commands. Turns are rapid pitch reversals, issued then measured. Each cell gives original followed by varied, separated by a dot.

| Initial estimate | Powers 45 / 50 | Floors 45 / 50 | Turns issued / measured |
|---|---:|---:|---:|
| Current Ready | 77 / 74 · 34 / 33 | 71 / 68 · 32 / 32 | 36 / 42 · 3 / 2 |
| Full | 75 / 72 · 32 / 31 | 70 / 68 · 30 / 30 | 35 / 41 · 6 / 3 |
| Earlier Ready only | 77 / 74 · 34 / 33 | 71 / 68 · 32 / 32 | 37 / 43 · 4 / 3 |
| Active change only | 75 / 72 · 32 / 31 | 70 / 68 · 30 / 30 | 35 / 42 · 7 / 3 |
| Original swap | 73 / 70 · 36 / 35 | 69 / 65 · 33 / 32 | 34 / 39 · 4 / 5 |
| Complete exchange | 73 / 70 · 36 / 35 | 69 / 65 · 33 / 32 | 34 / 39 · 4 / 5 |
| Fixed diagnostic | 74 / 71 · 36 / 35 | 69 / 66 · 33 / 32 | 34 / 39 · 4 / 5 |
| Foreign Ready only | 74 / 69 · 36 / 35 | 67 / 65 · 34 / 34 | 31 / 37 · 3 / 4 |
| Foreign active change only | 76 / 71 · 34 / 33 | 67 / 64 · 33 / 32 | 34 / 41 · 2 / 5 |

The active change altered movement before physical contact two on 32 original and 12 varied offers. Full and active alone both lost a third power on 181345 and 181348 and two powers on 182022, with zero gains and zero lost openings. Earlier Ready only held every nominal 45 mm grade. The complete swap lost four powers and one opening on original, then gained two powers on 182008 alone in varied. Both gains disappear with that history omitted.

**Exploratory split of the only rescue.** On 182008 the three initial short response sums were .638 / .511 / .649 from Ready. Using the other setup's preparation alone gave .260 / .492 / .476 and two powers at both heights on every shift. The other setup's active change alone gave .753 / .562 / .570 and no power. Together they gave .375 / .543 / .397 with two nominal powers but a floor of zero. The useful movement here came from a mismatched preparation. Retain this movement as a stress test of how joint response estimates are used. Require a learned correction to outperform this sort of unrelated change on independent responsive attempts before crediting it.

## Reproduction

No new arm access, controller deployment, sealed play or qualification. Prior bounce practice and known panels. Check from repository root with `sha256sum -c artifacts/cl1843_response_split/files.sha256`. For regeneration keep CL1840, CL1839 and earlier records, both plans and source files in the [CL1725 environment](../cl1725_preparation_effect/README.md) in a disposable copy without this study's results.json.gz.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 4 .venv/bin/python -m scripts.continual.response_split
taskset -c 4 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_response_split.py
```

Recorded 22.02 CPU seconds for the primary run, exploratory exchange, final regeneration and two eight-test checks. The primary forecasts and film scores matched after adding the exploratory roles. Regeneration reproduced both full panels.
