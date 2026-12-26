# CL1443 · Desk recordings rarely cover the renewed fourth contact

[Protocol](PROTOCOL.md) · [Offline comparison](../../scripts/continual/desk_window.py) · [Pinned rows](results.json) · [Tests](../../tests/test_desk_window.py) · [Public Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md)

**Keep the renewed player in simulation.** The largest gap is evidence for continuous optical control into the third powered hit, especially on the livelier surface. The recorded exchange cadence usually left time for the *first* renewed request. The simulated player then kept changing pitch. The old hardware sessions seldom had valid measurements that late. Their own trajectory affected what stayed visible, so this cannot establish a fixed time limit on a better player.

Align first activation on each of eight R8 recordings (51–58) with each powered contact from [CL1442](../cl1442_renew_motion/PROTOCOL.md) vision. Count from the second encounter until the first failure. The fourth contact earns a triple. Times are ms since activation. “Covered” requires a completed sampled status at or after the contact. “Table through” additionally requires ordinary table support at every earlier active sample. These are crossed timing checks on the same eight histories, never independent trials or predicted successes.

| Surface | Contact | Powered | Median ms | Covered | Table through |
|---|---:|---:|---:|---:|---:|
| Original | 2 | 17 | 312 | 136/136 | 136/136 |
| Original | 3 | 7 | 577 | 51/56 | 51/56 |
| Original | 4 | 1 | 815 | 4/8 | 3/8 |
| Livelier | 2 | 21 | 365 | 168/168 | 168/168 |
| Livelier | 3 | 13 | 680 | 89/104 | 71/104 |
| Livelier | 4 | 7 | 985 | 9/56 | 2/56 |

## The first renewed change is only part of the movement

The seven livelier fourths occurred at 853–1105 ms. Their first pitch change under renewed timing led by 187–372 ms, with 6–12 such changes before impact and another 12–18 later. Using the same exchange number on each Desk clock, 48 of 56 first changes have a completed row. All 48 had an acknowledgement timestamp before impact and at least 67 ms sampled lead, the [CL1432](../cl1432_opening_phase/README.md) median onset proxy including bus time. Only 30 have ordinary table support then. Just 12 have even the corresponding last pitch change's read before impact. Of the nine histories covering contact, only 53 and 56 cover it with uninterrupted table evidence, both on seed 142010. The original surface's sole fourth (142033) had seven renewed changes before contact and fourteen later. Its first renewed change led by 215 ms with support on seven Desk clocks.

No response model was fitted. The paired times include retained-profile exchanges. An acknowledgement of an old goal cannot certify a new write or a reversal. Desk reported median resolved elbow, wrist and shoulder onsets of 67, 133 and 200 ms. The physical opening lifted while this player dipped. A changed target means a change from the preceding issued pitch, without attributing causality to renewal.

## What the clocks and permissions establish

- **Completed exchanges.** The 197 intervals ranged from 32.07 to 34.52 ms (median 33.32), inside 16–55 ms. Across 205 completed rows, summed start-to-ack stages took 16.24–22.07 ms versus the 50 ms command window. The window starts before the logged exchange. Sample-to-ack median was 7.68 ms on writes. This excludes terminal failures and does not benchmark new compute.
- **Stops.** Six ended by optical expiry. Their first unsupported read was at 666–867 ms. Attempts 55 and 58 ended on timing discontinuities after completed samples at 567 and 732 ms. Desk reports terminal gaps around 66.5 and 68.8 ms. No missing feedback was filled in. The separate six-second cap is much later.
- **Support.** Use the latest delivered frame with a point and age under 70 ms on the host clock. A newer blank clears support. R8 may accept a qualified wrist fallback under 68 ms in a gap under 170 ms, or hold through verified reacquisition. Neither permission can be reconstructed from a wrist-presence flag. A fresh point alone cannot establish lock, valid rebound inference or clearance. The recorded 51 and 52 phase failures happened earlier despite visible points.
- **Simulation.** Both panels activated 32/32 releases and 0/4 holds. All eight triple prefixes had ordinary point support on every pitch change before contact four. Across entire traces, 43/283 livelier and 15/128 original renewed changes lacked that evidence. The simulator can continue until 120 ms since its last usable mark. Median longest unchanged active pitch runs were one and two reads respectively. Maximum pitch step .703° and excursion from the preactivation reference 2.988° fit the ordinary 1.75° and ±8° screens. This says nothing about device limits, load, other axes or settled return.

Next offline test the full sequence with missing and biased marks, verified holds, interrupted reads and actual delayed joint response. Score continued hits and restoration together. Preserve release, supervision and expiry protections. No hardware, launcher, private data or change to existing players.

Run `.venv/bin/python -m scripts.continual.desk_window` then `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_desk_window.py` from the repository root with the public Git object available. Python 3.12.14, standard library analysis, no random draws. Replay CPU .484 s and five tests passed. An initial read while original part 1 was pending produced no file. Both complete panels and hashes were verified on replay. In results, span arrays give minimum, median and maximum. Motion indices start at zero on activation. Plateau counts consecutive unchanged reads before stopping.
