# The unusual-shot correction preserved two rapid openings and saved none

The [TT1535 rescue](../tt1535_opening_probe/README.md) did not repeat on the other historical rosters. On 32 rapid-game openings, the TT994 correction fired twice, on 8862 and 13101. Both were already wins. Launch 5597 was the only prior fault. Its optical distance ratio was 0.864 and TT1001 offered no correction. **Keep the prior rule.** There was only one opportunity for a save against the registered gate of two.

| Historical first playable opening | Games | Archive wins | TT994 prior | Unusual | Offers | Activations |
|---|---:|---:|---:|---:|---:|---:|
| TT1366, TT1451 and TT1255 rapid games | 32 | 31 | 31 | 31 | 3 | 2 |
| TT478 retention on TT872 and TT892 | 48 | 46 | 44 | 44 | 9 | 0 |
| TT1301 and TT1395 on the TT957 practice deck | 20 | 18 | 18 | 18 | 2 | 0 |
| Original TT994 mixed games | 24 | 24 | 24 | 24 | 3 | 0 |

The [roster](protocol.json) fixed all series and receipts before screening activations or extracting opening awards. Earlier results were public. All 124 actual opening fingerprints were distinct and outside the TT1502 deck. First playable openings include replacement feeds. Opponent labels describe the games. Spin or changes on later replies need not occur on an opening. TT905 supplied the optical reference and threshold, so the TT478 check used earlier series.

At control six the player measures scaled camera distance to the fifth nearest observation. The unmodified TT994 unusual rule applies the TT1001 exit correction at control ten only if the distance exceeds its original threshold and TT1001 offers a change. Replay the original game memory at the opening, filling absent right and risk fields on TT478 from the TT994 prior endpoint. No retraining. Compare signed commands with the archive. Reconstruct each activation and every baseline mismatch in native play with live vision, checking arrivals and reissuing the changed commands to verify events. Identical actions inherit the original award.

Three TT892 openings changed at +10 under both TT994 variants. The archived player used TT888 adjustments. Launches 8867 and 12156 went from legal to fault, while 15477 stayed legal. This baseline difference matters for retention. The unusual rule remained inactive on all three. [Activation screen](screen.json) · [Results and native receipts](summary.json)

## Supplementary TT478 retention check

After observing zero opening activations, [register](replies.json) a check on later TT478 deliveries. Of 2,545 later shots, 110 crossed the optical threshold. Discard 13 of those whose baseline actions changed before +10. The screen found 29 matched activations. For a short native check, take the four shortest prefixes within 400 controls, one per game. Both variants returned 7185, 5790 and 14013 and failed on 13585. This length-selected subset provides limited evidence on retention. No games were continued. [Screen](candidates.json) · [Native evidence](retention.json)

[Enrollment](../../scripts/experimental/tt1580_opening_roster.py) · [Optical screen](../../scripts/experimental/tt1581_opening_screen.py) · [Native checks](../../scripts/experimental/tt1582_opening_witness.py) · [Later replies](../../scripts/experimental/tt1583_standard_replies.py) · [Tests](../../tests/test_tt1580_opening_roster.py)

Run the tests against the saved artifacts. For an independent rerun, use a clean copy with this artifact directory absent. The timings affect downstream hashes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1580_opening_roster
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1581_opening_screen 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1582_opening_witness 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1583_standard_replies design
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1583_standard_replies run 2
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1580_opening_roster.py
```
