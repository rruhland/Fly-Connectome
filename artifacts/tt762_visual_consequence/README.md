# Learn where an issued stroke sends the ball

**Carrying memory lowered prediction error on separate starts.** This is a readout trained after the games in chronological order. It made no change to the games. The error is mean Euclidean distance in centimeters to an optical estimate of the landing point.

| Prediction before observing the flight | Closing, 212 | Replication, 101 | First five attempts per replication game, 41 |
|---|---:|---:|---:|
| Center at 75 cm | 37.0 | 35.6 | 33.3 |
| Incoming camera alone, carry | 32.1 | 29.9 | 29.2 |
| Issued motion, reset per game | 35.7 | 34.8 | 35.0 |
| Issued motion, update wins only | 26.6 | 21.0 | 21.0 |
| Issued motion, all visible flights | 26.3 | 21.0 | 21.3 |
| Lock after closing | 26.3 | 21.6 | 22.4 |

Use TT761's cue +10 input, predicted contact of the issued movement, its departure forecast and squared terms. Predict with regularized least squares before accumulating the new observation's outer products. The target uses the first outgoing sighting between y = −0.55 and −0.20 m. Apply gravity alone to the visible position and velocity until the ball reaches table height. On the 301 legal returns this proxy differed from actual landings by 6.2 cm at the median and 12.5 cm at the 90th percentile. Native landing measurements are diagnostic only.

All 301 wins and 12 of 24 faults supplied targets. All missing targets were faults. Including observed failures reduced replication error by just 0.24 mm against wins alone and slightly worsened early predictions. That difference clears the literal sign check, but provides little evidence for useful learning from mistakes. Re-evaluating the closing block at its own endpoint gave 20.6 cm, and after the second block 20.1 cm. These are retention errors on earlier practice items.

[Protocol](protocol.json) · [Pre-update predictions](summary.json) · [Code](../../scripts/experimental/tt762_visual_consequence.py). Replay took 1.28 CPU seconds. Run `python -m scripts.experimental.tt762_visual_consequence run`.
