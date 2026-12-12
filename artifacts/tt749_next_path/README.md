# Does a good preceding stroke help via the next flight or the starting posture?

**The next flight accounted for most of the benefit.** In [TT582](../tt582_robust_downstream/README.md), 32 earlier arrivals each had two legal arm responses and four matching opponent draws. Rank the responses by the last visible depth minus absolute horizontal offset before the opponent's reply, measured in public camera coordinates. The mean values were 0.804 and 1.105 m. The following native TT553 return was legal in 90 of the 128 lower-scoring branches and 109 of the 128 higher-scoring ones.

Replay each pair of next arrivals in the nominal TT670 practice environment. For the TT742 rolling controller, combine the 25 public ball readings from one member with the encoder and reference history from either member. The simulated body uses its own newly issued commands beginning at the cue. Each cell counts legal next returns out of 128.

| Next flight | Body from lower score | Body from higher score |
|---|---:|---:|
| From lower score | 96 | 94 |
| From higher score | 117 | 116 |

Changing only the flight improved the count by 21.5 on average across the two starting postures. Averaging over four draws per original arrival, 15 parents gained, three lost and 14 tied. The gain was 14.5 in 64 compact pairs and seven in 64 lateral pairs. Switching only the posture gave −1.5 on average, with four parents gaining and four losing. These counts justify learning from the effect of the previous stroke on the next flight.

The interventions occurred on the native court with TT553. The crossed combinations above are model estimates for TT742. The placement measurement is observational and can covary with other shot properties. The four draws do not represent four independent parent games. This study took 55.2 worker CPU seconds and 1.3 in preparation.

[Protocol](protocol.json) · [All 512 model grades](summary.json) · [Implementation](../../scripts/experimental/tt749_next_path.py)

```bash
python -m scripts.experimental.tt749_next_path run
```
