# Rare low shots account for a quarter of the failures

Across 3,374 opportunities from TT806 and TT811, 47 had a visible tick-ten projection below 1.01 m at y = −1.53 m. Those included **25 of the 96 failures**. The same projection applied to the 960 TT742 training examples found just two that low. This threshold was chosen after inspecting outcomes. One later sight was missing. Projection is from the camera using the TT822 bounce-aware transformation. It estimates height at a plane, which can differ from actual contact height.

On the 2,400 visible shots in the last three panels, 31 projected low. Use fixed random features and recursive least squares to forecast this later reading earlier. Update after the result, weighting errors on failures fourfold. At cue, +3 and +6 the carried model captured 4, 2 and 13 low shots respectively. Mean absolute error by +6 was 6.0 mm, down from about 8.4 mm using the physical projection alone. The latter caught 18 of 31. Neither reached 60% recall. Stop this warning. [TT831](../tt831_low_coach/README.md) checks whether waiting for the actual later cue still allows a rescue.

[Protocol](protocol.json) · [Summary](summary.json) · [Source](../../scripts/experimental/tt830_low_sighting.py). Run `python -m scripts.experimental.tt830_low_sighting run`. About 4.3 CPU seconds.
