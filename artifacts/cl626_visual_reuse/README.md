# CL626 · Correcting for an observed height change spoiled successful contacts

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/visual_reuse.py) · [Audit](../../scripts/continual/visual_reuse_score.py) · [Evidence](results.json) · [Tests](../../tests/test_visual_reuse.py)

[CL574](../cl574_shifted_vision/README.md) recorded five movements that a privileged teacher found on prior losses. These were selected for success at three heights and sensitivity at intermediate heights. Use the same historical movement up to a later public camera reading. At that point the practice memory contains a predicted crossing height and commands for one earlier successful encounter. Read the difference between the new and remembered optical estimates. Translate each subsequent bounded reference with the local derivative of a [body model fitted from earlier table optics](../../scripts/experimental/tt1065_rotary_transfer.py), regularizing joint displacement and face rotation. Convert back to clipped joint rates. No later images enter the controller. Reconstruct all rates using only frames through the change.

| Player | Touch / 25 | Legal | Intermediate / 10 | Saved / lost | Median face rotation from nominal at shifted contacts |
|---|---:|---:|---:|---:|---:|
| Reuse movement | 25 | 18 | 3 | 0 / 0 | .43° |
| Translate preserving face | 25 | 11 | 3 | 0 / 7 | .64° |
| Reverse correction | 24 | 14 | 6 | 3 / 7 | 1.75° |
| Drop orientation penalty | 25 | 12 | 3 | 1 / 7 | .70° |
| Rotate joint columns | 25 | 11 | 4 | 2 / 9 | 5.14° |

**Stop this approach.** Every controller failed at least once on every launch. The arm retained contact but the proposed feedback broke seven legal shots. The native crossing can be sensitive to small pre-bounce shifts. Copying a measured displacement without preserving the velocity of the surface at actual contact was inadequate. This does not isolate the contributions of sensing, body response and collision timing. These five assisted histories are a stress test. No active learning or new live performance is inferred.

Translation step time over 695 replayed calls had median .15 ms, p99 4.59 ms and maximum 10.25 ms. This excludes sensing, the base movement and transport. Use CL510 settings and run `python -m scripts.continual.native_batch visual_reuse 0 1 2` followed by `python -m scripts.continual.visual_reuse_score`. The five selected arrivals are in those three slots. Primary developed and checked this study. CPU time 46.46 seconds.
