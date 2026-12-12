# One complete game with the earlier correction

The arm earned **two returns instead of one** on TT1187 game 5. This game was selected because [TT1242](../tt1242_rate_inverse/README.md) had saved one of its missed shots. It tests whether that correction survives live camera feedback, recovery and the partner's next reply. It provides no estimate of improvement across fresh games.

Start at the original memory and opening assignment. Keep ordinary timing and skill learning active. On slow shots the player uses the [TT1240](../tt1240_early_forecast/README.md) threshold and the fixed [rate correction](../../scripts/experimental/tt1242_rate_inverse.py). The first serve supplied no playable feed and no credit. The following point used launch 15284.

- The first changed command came at control 11 after onset of the second reception, four controls before the previous commitment. Camera and body history, incoming delivery and prior commands matched. The projected two-axis error was −31 and −104 mm.
- All ten commanded actions matched the isolated intervention. The formerly missed ball returned legally and the partner answered. The following shot was below the threshold. The arm hit its own half, ending the game.
- Reconstructing from public observations reproduced the decisions and final memory. A separate court replayed all 345 controls, verified all six racket contacts and reproduced the placement and event records. This uses the historical [paddle attachment](../tt1062_bounce_optics/README.md) with its known interference.

[Protocol](protocol.json) · [Game](game.json.gz) · [Witness](summary.json) · [Source](../../scripts/experimental/tt1243_early_game.py) · [Tests](../../tests/test_tt1240_early_forecast.py)

Run `python -m scripts.experimental.tt1243_early_game run` and in a new process `python -m scripts.experimental.tt1243_early_game witness` with the same environment as TT1242.
