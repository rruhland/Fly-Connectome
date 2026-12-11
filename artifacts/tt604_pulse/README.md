# Can late joint feedback reliably change forward speed?

**Stop.** Of the 14/16 incoming trials with paired visible exits, ten exceeded the registered +0.10 m/s speed difference for the positive versus negative pulse. The 75% criterion required eleven. The positive intervention matched all 13 prior legal shots but rescued none of the three misses. The negative intervention lost three successes and rescued none. Each legal shot was physically answered. The speed effect is sometimes substantial, including reversals of 1.13 and 0.72 m/s on two different incoming balls. It is too inconsistent for a simple correction rule on this evidence.

We drew eight ordinary previously reached [TT573](../tt573_new_motor_effects/expanded/independent-coverage.json) states per width by a fixed hash. At each one we reproduced the archived TT553 stock suffix, with equality of signed controls, camera/body observations, native events, placements and score, then ran both signs of the intervention. The arm received its usual public inputs. A camera-calibrated face and its learned encoder response give a current joint direction for closing the gap at the observed ball. We add the signed direction to the five active controls, respecting bounds, for at most four incoming controls at a measured face gap of 4–24 cm. The observed optical velocity near the arm is a proxy which can be affected by when the ball becomes visible.

The first differing command across the pair came a median 2.875 control intervals before the original physical contact, with range 2.25–5.375. The camera estimates were identical through the first differing control. Native timing was checked afterwards and is excluded from the controller. The pulse fired for 2–4 clocks. The matched diagnostic cost 161.55 process CPU seconds, including the shared prefixes and excluding worker initialization. These are practice interventions only.

[Protocol](protocol.json) · [Signed changes and scores](results.json) · [Direct motor law and branch checks](../../scripts/experimental/tt604_pulse.py)

```bash
python -m scripts.experimental.tt604_pulse design
python -m scripts.experimental.tt604_pulse run --part 0
python -m scripts.experimental.tt604_pulse run --part 1
python -m scripts.experimental.tt604_pulse report
```
