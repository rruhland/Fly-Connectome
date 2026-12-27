# CL1750 · Learning the arm before the first drop

**Ready conditioning helped start a bounce on 13 of 16 new simulated setups vs 11 for the original. Both earned 17 powers. Neither extra opening survived every timing shift.** The independent comparison with a generic starting model was smaller still. Keep the existing player.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/table_observer.py) · [Observer](../../scripts/continual/table_observer.cjs) · [Verification](../../scripts/continual/table_observer_score.py) · [Results](results.json) · [Tests](../../tests/test_table_observer.py) · [Hashes](files.sha256) · [Prior evidence](../cl1745_ready_credit/README.md) · [Timing](../cl1754_observer_margin/README.md) · [Matched challenge](../cl1752_prior_challenge/README.md)

Use 16 separate first attempts across four delivery schedules with varied placement, grip, ball, launch and arm response. The wrist and table views on each arm start with identical preparation. Every controller gets its own subsequent feedback. New conditions reuse familiar model families. Each attempt starts without bounce history on this arm. All have the same previously practiced bounce motor. This tests which joint response estimates transfer when entering another setup. It cannot show that table tennis alone taught bouncing.

The original uses the broad table response estimate directly. Cold starts with a generic impulse and independent uncertainty. Table uses a mean and correlation structure from CL952 and the magnitude of variation estimated in CL1704 on table movements across 256 arms. Both conditioned estimates use the same 60 ordinary Ready receipts with no extra motion. Frozen starts at the same conditioned table estimate and disables the within-drop joint response updates. Other feedback remains active throughout. The estimator sees earlier commands and encoders. A separate implementation reproduces the four priors, rates and actuator measurements and reissues the observations and command stream.

| Observer | Initial error, counts | Powers 45 / 50 mm | Reach 1 / 2 / 3 | Active updates | Full measured / issued rapid turns | Peak travel after expiry |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1.668 | 17 / 17 | 11 / 5 / 1 | 504 | 13 / 18 | 3.97° |
| Cold conditioned | 1.213 | 16 / 15 | 12 / 4 / 0 | 512 | 16 / 16 | 3.97° |
| Table conditioned | 1.019 | 17 / 15 | 13 / 4 / 0 | 502 | 12 / 17 | 3.89° |
| Same, frozen | 1.019 | 16 / 14 | 13 / 3 / 0 | 0 | 14 / 20 | 3.89° |

Initial error scores up to five increments on the same original movement before feedback updates, including hypothetical predictions after paths would diverge. Powers and all actual movement use each policy's own history. Use the [CL1748](../cl1748_posture_play/README.md) consecutive criterion. Medians were one across all four actors. On the common interval, original vs table measured speed was 20.41 vs 19.87°/s and jerk per speed 475 vs 480 s⁻². Four extra table-conditioned holds stayed inactive.

**Where it changed.** Learning during preparation gained openings on 175064 and 175136 against the original and displaced one repeat each on 175055 and 175082. Only the 175064 gain distinguished table from cold preparation. At 50 mm both earned 15. Active updates recovered a second lift on 175082 vs frozen, still short of the original's three. Removing any single decisive setup erases the relevant one-lift advantage. No promotion. The runs used 671.96 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for i in $(seq 0 19)
do
  players="prior cold table frozen"
  if test "$i" -ge 16
  then
    players=table
  fi
  for actor in $players
  do
    .venv/bin/python -m scripts.continual.table_observer "$i" "$actor"
  done
  .venv/bin/python -m scripts.continual.table_observer_score "$i"
done
.venv/bin/python -m scripts.continual.table_observer_score
.venv/bin/python -m pytest -q tests/test_table_observer.py
```
