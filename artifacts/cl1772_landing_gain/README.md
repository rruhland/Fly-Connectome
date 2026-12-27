# CL1772 · Learning a rate response across paired disturbances

**The motor learned with lift and motion scores passed the replay screen.** 118 powered lifts against 107 on 88 later offers. Five saved openings, none lost. The explicit landing penalty displaced an opening and cost three lifts relative to the simpler objective. Test the score-only motor under [responsive cameras](../cl1774_landing_play/README.md). Removing side evidence is an informative control.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/landing_gain.py) · [Center](center.json) · [Score](score.json) · [Evaluation](../../scripts/continual/landing_gain_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_landing_gain.py) · [Hashes](files.sha256)

## Motor and practice

At each read mix four smooth basis functions of the current estimated time to arrival. Each of the three pitch joints gets a learned rate change, modified by the preparation offset, early projected lateral position, current three-read response estimate and last issued rate. Freeze the optical projection on the first rising mark after a distinct earlier mark. Project a quarter second along the measured slope. The others keep updating. Input always comes from public history. Apply the ordinary joint acceleration, position, visibility and expiry limits.

Fit 60 coefficients from 32 [CL1771](../cl1771_paired_departure/README.md) releases and 70 active movements from the earlier 72 [CL1755](../cl1755_strike_lookup/README.md) films. Both methods use the same initial search noise, 24 rounds, 32 paired perturbations per round plus three references. Use the best nine to update proposal means and scales. Use earlier simulated lift scores at 45 and 50 mm across three timings, additional credit for reaching one, two and three, cost for displaced play and CL1699's pitch movement penalty. Paired releases count 2.25 times. Center also penalizes displacement of the pair midpoint at crossing three, measured relative to 76 mm and clipped at twice that, including an explicit missing-crossing penalty. Practice powers 138 → 144 and 145 respectively. Center error .768 → .755 vs .767 score-only.

## Hold the camera stream, reissue the arm

Each offer starts with the table estimate conditioned on that recorded preparation. Upward paddle speed must exceed 50 mm/s. Count successive lifts before expiry starting at physical contact two. Minima sum the worst count per attempt over 13 shifts within ±10 ms. Pitch turns are issued / measured. Freeze disables response learning after Ready while current encoder feedback remains.

| Actor | Powers 45 / 50 mm | Minima | Reached 1 / 2 / 3 | Openings displaced | Turns |
|---|---:|---:|---:|---:|---:|
| Original | 107 / 99 | 91 / 90 | 74 / 28 / 5 | 0 | 64 / 62 |
| Center | 115 / 112 | 105 / 103 | 78 / 30 / 7 | 1 | 57 / 57 |
| Score only | 118 / 111 | 108 / 104 | 79 / 33 / 6 | 0 | 59 / 56 |
| Score without side | 119 / 113 | 107 / 103 | 79 / 33 / 7 | 0 | 48 / 45 |
| Score with reflected side | 117 / 112 | 98 / 95 | 79 / 32 / 7 | 0 | 53 / 49 |
| Original frozen | 106 / 98 | 85 / 84 | 74 / 28 / 4 | 1 | 58 / 66 |
| Score frozen | 115 / 110 | 104 / 101 | 79 / 30 / 6 | 1 | 58 / 53 |

Score-only earned 34 vs 31 on 28 first attempts, 55 vs 46 on the newest 40. Omitting its best setup left seven extra powers overall. Peak observed pitch travel after expiry remained 3.89°. In the post hoc audit all five opening saves came from speed. The original already passed 50 mm and failed the upward speed threshold. Removing side preserved them. See the [factorial comparison](../cl1775_landing_terms/README.md). The five saves yielded nine of the 11 net extra powers. This test cannot establish changes in later observation, on-arm behavior or learning across successive drops.

Practice took 93.53 and 88.64 CPU seconds, evaluation 7.70.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.landing_gain center
.venv/bin/python -m scripts.continual.landing_gain score
.venv/bin/python -m scripts.continual.landing_gain_score
.venv/bin/python -m pytest -q tests/test_landing_gain.py
```
