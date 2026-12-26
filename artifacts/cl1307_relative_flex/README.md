# CL1307 · Recover tool dynamics from ordinary play

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/relative_flex.py) · [Evaluation](../../scripts/continual/relative_flex_score.py) · [Data](results.json)

**Using the difference between the visible lens and blade did not beat the simpler blade-only measurement.** A useful change was to anchor the conversion from pixels to movement to the visible paddle radius, integrate over a short exposure and fit only the small remaining scale error and offset per drop. Each setup starts with a CL1275 fit. Each new attempt contributes historical joint movement, image centers and timestamps. The response is a nonnegative mixture of damped modes. Substantial errors receive less weight. Only past attempts train the forecast for a new drop.

These are conditional mean absolute errors in mm/s of paddle speed at later simulated contacts. Columns are the two [CL1305](../cl1305_lens_memory/README.md) play histories. Their setups overlap. As in CL1274, the scorer gives every method the same contact time and subsequent commands and forecasts their effects from about 100 ms before contact. Contact times and outcomes stay outside learning. Score through the first failed return. Of 34 and 37 eligible later contacts, one in each column lacked the required forecast window.

| Measurement and method | Lens memory, 33 | Startup clock, 36 |
|---|---:|---:|
| Original startup fit, no updates | 26.58 | 32.62 |
| Original fit updated after each drop | 38.77 | 47.79 |
| Original updates with measured lag from lens | 37.21 | 38.88 |
| New fit with relative blade and lens movement | 20.73 | 23.36 |
| Relative fit with missing, mislocated and noisy lens points | 20.18 | 24.98 |
| Blade movement with lag from lens | 19.99 | 22.81 |
| Blade alone, startup lag | 22.90 | 27.89 |
| Blade alone, infer lag against prior response | 21.84 | 24.30 |

The final two comparisons are exploratory. The last variant searches for an alignment consistent with previously learned motion and uses that alignment to fit the completed attempt only. It improved over frozen startup after omitting any one room, though just 21.2 to 21.0 in the closest case. The lens itself is optional, which matters for a different physical mount. Test this variant in [CL1308](../cl1308_flex_play/README.md) before inferring gains in play. No hardware recordings.

Run `python -m scripts.continual.relative_flex_score`. CPU 4.41 s.
