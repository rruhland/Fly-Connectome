# CL261 · Coordinated movement changes the outgoing velocity

[Protocol](PROTOCOL.md) · [Direct readout](../../scripts/continual/range_control.py) · [Native branches](../../scripts/continual/range_trials.py) · [Scoring](../../scripts/continual/range_score.py) · [Results](results.json)

Keep the same practiced movement and incoming estimate for every alternative within a shot and surface. Request +.65 m/s forward and +.50 m/s upward. Map the part transverse to the practiced face through CL241's local angular readout. Convert the normal component, accounting for rotation, to a joint-rate adjustment via the learned TT1065 body map. Retain joint and command limits. Compare the matched opposite request and each change alone. These are the same 85 historical states in each condition. The muted baseline uses CL259's external calibration throughout this diagnostic.

| Condition | Movement | Contacts | Legal A / B | Stable | Saved / lost |
|---|---|---:|---:|---:|---:|
| Regular | Original | 70 | 40 / 17 | 49 | — |
| Regular | Combined | 63 | 36 / 16 | 45 | 6 / 11 |
| Regular | Reversed | 71 | 24 / 12 | 27 | 0 / 21 |
| Regular | Angle | 69 | 40 / 18 | 52 | 2 / 1 |
| Regular | Rate | 65 | 39 / 17 | 49 | 6 / 7 |
| Muted | Informed | 57 | 7 / 2 | 1 | — |
| Muted | Combined | 55 | 18 / 7 | 11 | 17 / 1 |
| Muted | Reversed | 56 | 2 / 1 | 1 | 0 / 6 |
| Muted | Angle | 56 | 8 / 3 | 4 | 4 / 2 |
| Muted | Rate | 55 | 15 / 6 | 9 | 14 / 2 |

On muted the combined request retained 54 of 57 previous contacts and shifted 50 of 54 matched separations in the intended direction. Median forward and upward changes were +.205 and +.286 m/s. The request rescued 17 shots on 13 launches, including seven stable wins, and uniquely covered three shots that neither component nor the original could handle. The rate change alone also passed. Compare both when learning.

Shortfall here means a forward departure projected to table height before crossing the net under gravity alone. This rough proxy marked 22 muted departures originally and ten with the combination. Only two of the 17 rescues came from the original 22. The live own-half faults in CL260 are a different measure. No general shortfall classifier is supported.

On regular the combined request retained only 22 of 26 contacts in B, below the 85% criterion. Both combined and rate alone lost legal shots overall. A permanent increase is inappropriate. [CL262](../cl262_surface_memory/README.md) uses earlier camera tracks to estimate when to compensate.

Run python -m scripts.continual.range_trials for 0 and 1 separately under CL161 settings, then python -m scripts.continual.range_score. 1,506 branches, 37.76 CPU seconds.
