# CL827 · A fitted dead zone missed the recorded shoulder reversal

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/desk_play_fit.py) · [Scores](results.json) · [Tests](../../tests/test_desk_play_fit.py)

**Reject the added play operator.** On the public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) recordings, lowering gain alone reduced average position error. The held steps that matter for post-motion jitter remained difficult. No controller, simulator default or device setting changed.

Fit only on R7 activations 41–50. Reissue the logged pitch targets on the [CL809](../cl809_held_timing/README.md) 30 Hz grid with the 32 ms response knot. Compare the existing normalized curves with their [CL696](../cl696_desk_response/README.md) terminal gains (.742, .974, .912), a single fitted multiplier per joint (.775, .998, .922), and a nonnegative unit-sum mixture of four history-dependent responses per joint. The latter remove up to 0, 2, 4 or 8 encoder counts of target travel on each side. The loss combines position and signed steps plus a penalty on the three nonzero-width weights. This identifies no physical backlash width.

## Development activations 51–55, 57 and 58

One count is 360/4096°. Held means no change of pitch targets before the evaluated interval. Errors in steps are sums of the absolute difference of signed increments. Of 180 held axis intervals, 28 moved by at least two counts. Final is the sum of absolute per-activation travel errors after the last write.

| Model | Position MAE ° | Changed error | Held error | Missed / opposite / false material moves | Final travel / error |
|---|---:|---:|---:|---:|---:|
| Normalized | .257 | 427 | 131 | 5 / 1 / 12 | 54 / 13 |
| Original | .201 | 408 | 129 | 10 / 0 / 7 | 49 / 8 |
| Fitted gain | .204 | 416 | 128 | 8 / 0 / 8 | 50 / 9 |
| Fitted play | .213 | 412 | 139 | 7 / 1 / 15 | 49 / 10 |

Recorded final travel was 43 counts. No model captured the shoulder reversal during the hold on 51. Predicted shoulder onset there was about 133 ms against 200 ms recorded. Including 56, the source of a separate simulated perturbation, adds 31, 31, 31 and 32 held error counts respectively. These are previously examined short histories. Use the original gains as a stress in [CL828](../cl828_drive_gain/README.md). Do not infer safe motion or a settling time from this fit.

Run `python -m scripts.continual.desk_play_fit` with the pinned real-bouncing object available locally. About .04 Python CPU seconds.
