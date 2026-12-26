# CL1405 · Learning a preferred range preserved the original result

[Protocol](PROTOCOL.md) · [Practice](fit.json) · [Results](results.json)

Learn a per-joint travel range and braking rate from optical and response features. Supply the remaining initial travel as an additional input in the known condition. Compare against separately trained blind, neutralizing the new input after training, and the table prior. Changes remain subject to the original bounds. Same fixed CL1404 histories.

| Original boundaries | Previous | Known | Blind | Neutralized | Frozen response |
|---|---:|---:|---:|---:|---:|
| Repeat | 32 | 32 | 31 | 32 | 22 |
| Fresh | 23 | 23 | 23 | 23 | 25 |

The known variant preserved both triples, lowered mean squared changes in pitch increments by 1.2% and .7%, and gained nothing. Center tied on both panels. With restricted downward movement one extra fresh hit survived neutralizing the headroom signal. No evidence of useful action credit for that input. Stop before a full camera run.

Run `python -m scripts.continual.travel_room` and `python -m scripts.continual.travel_room_score`. CPU 46.69 s.
