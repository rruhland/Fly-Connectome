# CL1107 · Spreading a revised movement smoothed the command and kept the same three losses

[Protocol](PROTOCOL.md) · [Motion](../../scripts/continual/swing_join.py) · [Results](results.json) · [Tests](../../tests/test_swing_join.py)

Replay all 139 original [CL1102](../cl1102_inward_play/README.md) approach states, holding earlier history constant. The 24 opening returns stayed legal in every role. On 115 follow-ups the original makes 91, with the other 24 ending games. Check each motion at nominal height and ±1 mm. Stable requires all three wins. Each matched intervention ends with the current award. These counts cannot be added together as a rally.

| Revision | Touched | Legal | Saved / lost | Stable | Command jerk / speed | Measured jerk / speed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 100 | 91 | 0 / 0 | 82 | 461.9 | 359.9 |
| CL1102 immediate | 99 | 88 | 0 / 3 | 80 | 472.6 | 372.2 |
| Same estimate, smooth | 99 | 88 | 0 / 3 | 80 | 442.5 | 360.1 |
| Practice frozen, smooth | 99 | 87 | 0 / 4 | 79 | 444.0 | 363.9 |
| No practice, smooth | 101 | 90 | 0 / 1 | 81 | 436.8 | 354.2 |
| Future observation, smooth | 102 | 94 | 3 / 0 | 86 | 439.8 | 355.1 |

Both active estimates start with CL909 practice and receive later observations on the original trajectory. After the four issued rates, minimize squared second differences in the join, bounding rates and preserving their sum and the entire tail. Reference clipping and physical lag can still affect position. The last two columns are pooled finite difference norm ratios in s⁻², computed within the first 18 approach samples or less if the shared trace ends sooner.

Compared with the immediate join, the new join reduced command jerk relative to speed by 6.4% and measured jerk by 3.2%. It displaced exactly the same wins on game and leg pairs (14,2), (14,10) and (18,1). Measured motion was about level with the original. Only the diagnostic given a later observation early passed. Keep the join available for new targets and preserve the original player.

Run the following in a disposable checkout. Capturing again changes timing and manifest hashes. Recorded CPU 308.81 s.

```sh
python -m scripts.continual.native_batch swing_states 0 1 2 3
python -m scripts.continual.native_batch swing_trials 0 1 2 3
python -m scripts.continual.swing_score
```
