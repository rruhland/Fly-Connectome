# CL320 · Prescribing a normal speed broke reliable table returns

[Protocol](PROTOCOL.md) · [Shared effect](../../scripts/continual/effect_servo.py) · [Verification](../../scripts/continual/effect_servo_score.py) · [Results](results.json)

The same speed calculation as CL316 at the center of a level wrist paddle now applied to moving table contacts. Forecast a desired velocity using gravity. Project the practiced terminal joint rate onto the request, accounting for rotation and the optically measured base offset. Run the CL308 servo with this target. Only optical arrival errors on earlier shots update the estimate of table response. These native cuts reuse 40 archived cues across both target directions and tables. The later camera tracks are from the original movements. Each optical measurement preceded contact on every contacting branch.

| Request | Regular contacts / legal / target / stable | Muted contacts / legal / target / stable |
|---|---|---|
| Shared effect | 68 / 38 / 34 / 24 | 58 / 11 / 11 / 0 |
| Same, frozen forecast | 70 / 49 / 42 / 27 | 32 / 3 / 3 / 0 |
| Zero prior joint rate | 68 / 43 / 38 / 27 | 58 / 11 / 10 / 0 |
| Without stand translation | 68 / 47 / 40 / 32 | 59 / 8 / 8 / 0 |
| Previous empirical | 65 / 56 / 49 / 51 | 60 / 38 / 33 / 17 |
| Previous reset | 68 / 58 / 50 / 56 | 31 / 4 / 3 / 0 |

Against empirical the new readout gained two legal returns on regular and lost twenty. On muted it gained none and lost 27. Relative to its own freeze the eight extra muted targets equal the eight lost regular targets. No muted win survived both one millimeter perturbations. Stop this projection. A nominal velocity computed from contact geometry does not guarantee that accelerating joints will deliver it. The empirical adjustment preserves practiced rates completely in the absence of evidence for a surface change. Consider learning such rate adjustments directly from earned awards.

Both CL310 policies reproduced all commands and outcomes. Four cases, 1,660 branches, 93.21 worker CPU seconds. Run `python -m scripts.continual.effect_servo_trials SLOT` for slots 0–3 under CL161 settings. Run `python -m scripts.continual.effect_servo_score` and `pytest tests/test_effect_servo.py`.
