# CL525 · Joint response depends on when we read it

[Plan](PROTOCOL.md) · [Detector and native test](../../scripts/continual/relative_drive.py) · [Results](results.json) · [Movement test](../cl527_conditional_drive/README.md)

An independent review found the wrist responded more strongly than the shoulder and elbow on seven shifted recordings and zero of seven nominal ones. These were the non-handle online recordings from CL516, CL517 and CL521. The cameras, body and physics changed together. To separate causes we drove each of those 14 command sequences through eight combinations of servo gain, delay and load, holding the ball clear. The two sampling phases use the same 112 native trajectories.

At each 30 Hz exchange, keep joint steps of at least three encoder counts following a step of at most one count and no measured displacement. Estimate the response as summed command times subsequent displacement divided by summed command squared. Use one fit for shoulder and elbow, another for wrist roll. After two examples per fit, flag a higher wrist response. The detector only sees quantized steps and encoders. A run counts once if it ever flags.

| Servo gain | Delay | Standard mass | 1.33× mass | Early read, standard | Early read, 1.33× |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 1/14 | 0/14 | 14/14 | 13/14 |
| 1 | 6.25 ms | 13/14 | 12/14 | 10/14 | 11/14 |
| 0.91 | 0 | 0/14 | 1/14 | 14/14 | 13/14 |
| 0.91 | 6.25 ms | 13/14 | 13/14 | 9/14 | 12/14 |

The relative response mostly identifies actuation delay across these gains and loads at the original read time. Move the encoder sample from 33.33 to 16.67 ms after the command and unchanged actuation frequently looks delayed. The physical timing candidate [CL524](../cl524_wrist_exchange/README.md) therefore fails the detector screen. Never promote this as a reusable hardware context label. An additional risk is that changing the controller changes which movements provide evidence.

Use CL510 settings and run `python -m scripts.continual.relative_drive`. Independent signal proposal and exploratory history review by latent_transfer. Primary designed and ran the matched intervention. 219.68 CPU seconds.
