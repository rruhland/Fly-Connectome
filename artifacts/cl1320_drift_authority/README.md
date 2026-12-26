# CL1320 · Which motion changes the sideways exit?

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/drift_authority.py) · [Data](results.json)

**The same three-degree correction is too large on some starts and too small on others.** On 31 active CL1296 drops, increasing simulated mount tilt by one degree increased lateral ball speed after first contact in every case, median 45 mm/s. Removing spin changed speed by a median 171 mm/s. Reversing it changed speed by 343 mm/s. Neither the spin nor the cause of sideways motion on hardware is known.

Keep the recorded requests and change one simulated condition at activation, before the first contact. Rotate the attachment about the local axis while preserving the modeled deflection. Alternatively change only the initial angular velocity or friction. For the optical correction use the change of the ball's apparent horizontal position relative to the paddle between two visible lows. Scale to approximate speed with a 20 mm ball radius, divide by a nominal 3 m/s impulse and oppose the implied angle up to three degrees. Missing history gives no correction. The corrected drops never feed into later history.

| Intervention | Mean absolute first outgoing speed along handle, mm/s | Any third contact | Powered second | Consecutive pairs |
|---|---:|---:|---:|---:|
| Unchanged | 146 | 16 | 21 | 3 |
| Previous optical shift | 152 | 14 | 15 | 2 |
| Reversed previous shift | 154 | 13 | 19 | 4 |
| Same drop in hindsight | 62 | 26 | 21 | 6 |
| Zero spin | 66 | 27 | 21 | 7 |
| Reversed spin | 186 | 11 | 20 | 2 |
| Frictionless | 81 | 25 | 21 | 7 |

The outgoing velocity is the world component along the nominal handle axis. One additional unactivated offer remained unscored. Selecting an angle per drop in hindsight from seven settings, −3° to +3° inclusive, yielded 23 powered seconds and ten pairs. This is a measure of sensitivity, unavailable to the motor. Using just the last shift lost seven powered hits in aggregate. It helped only in room 2, where simulated spin stayed consistently signed.

All eight [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) low-to-low image displacements were positive, .89 to 3.58 held radii. The simple correction would hit its limit on six. The projection includes perspective and paddle motion. These measurements do not identify physical spin or justify a specific racket angle. [CL1321](../cl1321_landing_bias/README.md) separates persistent and reversing conditions.

Run `python -m scripts.continual.drift_authority` with the Desk 65 Git object. CPU .92 s excluding child processes.
