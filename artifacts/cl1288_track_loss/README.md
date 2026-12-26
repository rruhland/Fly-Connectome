# CL1288 · Which observation loss changes play?

[Protocol](PROTOCOL.md) · [Generation](../../scripts/continual/track_loss.py) · [Verification](../../scripts/continual/track_loss_score.py) · [Tests](../../tests/test_track_loss.py) · [Results](results.json)

Two 70 ms interruptions after ordinary activation cost 31–32 powered hits when the side ball disappeared. Paddle loss alone cost three. Keep the CL1272 two-camera setups, rebound switches, warmed motor and all subsequent learning. Discard detector output after acquisition. The complete interruption withholds both views from the player while upstream camera processing continues. These are artificial stresses. They do not describe the frequency of losses in the real recordings.

Each row has four simulated histories of eight offers and four held controls. All had one missed activation and zero false starts on the holds. Powered contacts require upward normal speed above 50 mm/s and a rise of at least 45 mm. Exclude the first contact. Pairs and triples are consecutive starting at the second. Early stops are within 500 ms of activation, including any natural episode endings with lost sight.

| View lost | Early stops | Second | Pair | Triple | Powered hits | Median | Sustained warnings |
|---|---:|---:|---:|---:|---:|---:|---:|
| None, CL1272 | 3 | 26 | 20 | 4 | 55 | 2 | 0 |
| Paddle center | 3 | 26 | 18 | 4 | 52 | 2 | 1 |
| Side ball | 26 | 13 | 5 | 2 | 23 | 0 | 0 |
| All deliveries | 26 | 14 | 5 | 2 | 24 | 0 | 0 |

The first changed trace commands after paddle loss were on later offers in three of four rooms. None changed in the other room. For the ball and total interruption the first trace change occurred at 300–333 ms on the simulated release clock, in the first or second offer. The normal estimator drops the next position if it cannot form velocity from consecutive side samples, sometimes exhausting the original 120 ms observation window. See [CL1289](../cl1289_reacquire_play/README.md) for measured reacquisition and [CL1290](../cl1290_gap_lessons/README.md) for the delayed calibration effect.

Run `python -m scripts.continual.native_batch track_loss 0 1 2 3` then `python -m scripts.continual.track_loss_score`. Reported Python CPU 408.84 s generation and 138.11 s verification. Replay uses the archived detector packets, reissues motor commands and checks actuator motion, collision outcomes, dense fits and delivery times. It does not independently render the images again.
