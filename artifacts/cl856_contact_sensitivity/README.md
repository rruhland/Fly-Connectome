# CL856 · Shaping paddle acceleration cost a fourth strike under either error model

[Protocol and derivation](PROTOCOL.md) · [Action readout](../../scripts/continual/contact_sensitivity.cjs) · [Pitch controller](../../scripts/continual/observed_pitch.cjs) · [Runner](../../scripts/continual/contact_sensitivity.py) · [Verification](../../scripts/continual/contact_sensitivity_score.py) · [Scores](results.json) · [Tests](../../tests/test_contact_sensitivity.py)

**Stop all four changes.** The vertical-offset version preserved nine pairs but lost fourth on 85405. The phase version lost the pair on 85411 and fourth on 85414. Neither gained one elsewhere. Holding the vertical coefficient at its table estimate gave identical pair and fourth results. Flat matched the original counts with fewer total hits. All versions changed commands on all ten permitted releases. All missed 85402 and 85416. No early or waiting activation.

## Twelve [CL854](../cl854_response_recall/README.md) releases at two seconds with six held waits

| Speed variation | Active second / pair / fourth | Active / near 16 cm | Open | Paddle speed at second mm/s | Second rise mm | Full increments / changed pitch axes |
|---|---:|---:|---:|---:|---:|---:|
| Original | 9 / 9 / 6 | 35 / 10 | 5 | 164 | 115 | 464 / 1169 |
| Flat | 9 / 9 / 6 | 33 / 12 | 5 | 151 | 117 | 437 / 1150 |
| Phase translation | 9 / 8 / 5 | 30 / 10 | 5 | 142 | 109 | 462 / 1162 |
| Vertical offset | 9 / 9 / 5 | 34 / 11 | 4 | 154 | 115 | 487 / 1117 |
| Vertical, fixed coefficient | 9 / 9 / 5 | 34 / 8 | 4 | 154 | 115 | 487 / 1121 |

The speed and rise medians include second impacts on accepted releases. Count full eight-count pitch steps among all changed pitch coordinates. The vertical offset required more full increments in fewer changes than original. Neither hypothesis improved median second speed. No evidence of a longer sustained run follows from these censored counts.

| Speed variation | Jerk per speed | Turns per moving s | Median / max excursion ° | Turns after expiry |
|---|---:|---:|---:|---:|
| Original | 585 | 14.90 | .043 / .175 | 3 |
| Flat | 637 | 14.73 | .139 / .190 | 4 |
| Phase translation | 624 | 16.04 | .109 / .333 | 7 |
| Vertical offset | 743 | 16.25 | .122 / .238 | 5 |
| Vertical, fixed coefficient | 768 | 16.84 | .130 / .238 | 5 |

Excursion covers the 500 ms after command expiry on 85407, 85411, 85413 and 85417 where all arms stopped updating. See [CL846](../cl846_clock_rebound/README.md) for how it separates movement back from continued travel. Other responses remain in the records.

The derivation approximates vertical motion on a horizontal face. A change to the time of the same descent has a different velocity derivative from a change in initial height. Each model conditions only the current change, using four learned blade filters and the same pitch estimate as the original. Existing effort learning and optical activation stay active, including in the fixed coefficient control. Zeroing the additional rows reproduces the CL761 conditional readout in the numerical test. The inputs and setup retain all CL854 assistance. Motion is simulated. No hardware changes or physical conclusions.

Use the CL854 environment and run `python -m scripts.continual.contact_sensitivity`, `python -m scripts.continual.contact_sensitivity_score` and `python -m pytest -q tests/test_contact_sensitivity.py`. About 207.91 Python CPU seconds excluding Node and tests.
