# CL1126 · Rebound experience helped after restart, including experience from other desks

[Protocol](PROTOCOL.md) · [Session](../../scripts/continual/restart_law.py) · [Player](../../scripts/continual/restart_law.cjs) · [Checks](../../scripts/continual/restart_law_score.py) · [Results](results.json) · [Tests](../../tests/test_setup_transfer.py)

Start again at each of the four [CL1096](../cl1096_drifting_desk/README.md) and four [CL1124](../cl1124_setup_transfer/README.md) installations. Rerun the original camera and joint calibration with new seeds. Compare resetting everything to carrying just the mean of earlier optical rebound measurements, with one vote alongside each new lesson. All players continue learning. The harness selects the source of the saved number. Automatic recognition of a returning setup remains untested.

| Restored information | First active second / 8 | Next / 8 | Pairs / 16 | Through fourth / 16 | Total active hits | First ratio MAE | First timing MAE in ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| None, initial .8 | 3 | 3 | 2 | 1 | 9 | .134 | 40.3 |
| Same setup | 5 | 4 | 3 | 1 | 16 | .012 | 24.5 |
| Next desk in roster | 5 | 3 | 3 | 1 | 16 | .058 | 31.8 |
| Mean of other seven | 5 | 3 | 3 | 1 | 15 | .058 | 28.5 |

Timing uses only the five first releases with a measured second contact and prediction under all four players. The JSON also reports separate available-case means. First ratio errors compare the opening estimate with simulated restitution across all eight setups. Two first offers and four later releases never started in every condition. Each condition made no active move on all eight held descents. Zero runs of eight. Two seconds of observation per offer, with up to two open trajectories per player.

**Same-setup memory gained first strikes on 112604 and 112622 and a later strike on 112620 over cold.** No losses of active second contacts or pairs. Only same-setup memory won 112620. Both cross-setup controls matched first-drop successes. The fairly low rebound distribution makes the .8 cold start a weak comparison. There is evidence for transfer of a useful general estimate, insufficient evidence that knowing which desk supplied the experience helps on the first try.

Measured jerk per speed fell from 749 to 724 and rapid turns from 2.66 to 2.08/s on matched local vs cold windows. All players had six flagged first preparations. Local memory and the population mean added a flag before the held descent on 112621. The other-desk condition added one before 112620. Keep this simulation comparison. Require recovery after play and test an unexpected ball change before relying on remembered physics. No real connection or launch changes.

Run `python -m scripts.continual.native_batch restart_law 0 1 2 3` then `python -m scripts.continual.restart_law_score`. Generation used 689.80 Python CPU seconds and replay used 258.92.
