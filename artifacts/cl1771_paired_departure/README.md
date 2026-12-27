# CL1771 · Can the arm steer two opposite releases?

**On the first visible rise a common correction for both spins did as well as choosing independently.** Under the timing and motion requirements, both signs could reach two powered lifts in six of 16 contexts. Two succeeded originally. A shared correction means one option per context chosen in hindsight. A single option across all contexts succeeded on at most three. A different choice per spin failed the gate.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/paired_departure.py) · [Envelope and verification](../../scripts/continual/paired_departure_score.py) · [Summary](../../scripts/continual/paired_departure_summary.py) · [Results](results.json) · [Tests](../../tests/test_paired_departure.py) · [Hashes](files.sha256)

## Arriving at a decision

Generate 16 one-drop contexts each with two opposite x spins of magnitude 7.5–11.5 rad/s. Use a lively simulated response of .78 or .80. The same prepared player starts every run, with the [CL1750](../cl1750_table_observer/README.md) table estimate conditioned on 60 Ready readings, earlier bouncing practice and online joint response updates. Opposite spins get fully rendered side and wrist observations of their own attempt. Check that the preparation and the complete mechanical state after the first 16 passive frames agree apart from that spin. Verify sensor delivery, actuator receipts, decisions, pitch trajectory and physical contacts. The two issued histories first differed at or after different observations in 14 contexts. Two pairs never differed.

The ordinary player reached at least one, two, three, four and eight powers on 27, 16, 4, 0 and 0 of the 32 attempts. There were 47 lifts at both 45 and 50 mm, dropping to 40 when summing individual minima across nominal and ±10 ms. Score consecutive lifts from physical contact two with upward speed above 50 mm/s, required rise and contact before expiry. The initial bounce earns zero.

| Earliest change | Attempts with cue | Reads from first different observation, median | Both earn 2 at 50 mm | Both earn 2 at all timings | Also quiet |
|---|---:|---:|---:|---:|---:|
| Unmodified | — | — | 3 | 2 | 2 |
| At activation | 30 | −3 | 11 / 11 | 9 / 9 | 5 / 6 |
| First rising mark | 28 | +1 | 10 / 10 | 8 / 8 | 6 / 6 |
| Next distinct mark | 28 | +2 | 5 / 5 | 5 / 5 | 4 / 4 |

Each cell shows shared / independent choices among 312 [CL1721](../cl1721_steering_room/README.md) rate changes per cue and identity. Quiet means no increase in rapid measured or commanded pitch reversals and available pitch travel after expiry at most .2° over original, per release. Include every context even if one or both lack the cue. The single extra quiet success at activation would require an unavailable distinction between spins. Beyond the fork, these alternative movements receive their own arm evidence with the recorded camera history held. Neither the choices nor the timing assessments are deployable policies.

## Which motion is controllable?

The nominal separation along world y at the third disk-plane crossing had a median 93.9 mm. The diagnostic records signed planar offset, even if the crossing falls outside the face. Over 4,359 first-rise alternatives with matched observations of that crossing, a common change shifted the pair midpoint by 11.86 mm on average in magnitude. The signed separation changed by just 1.85 mm in mean absolute value. This supplementary comparison conditions on both crossings being observed, counts dependent options and uses no timing shifts. It motivates learning to center a pair in [CL1772](../cl1772_landing_gain/README.md).

245.72 CPU seconds including generation and the aggregate. Four block files contain full branch scores and mechanical histories.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.paired_departure 0 16
for i in 0 4 8 12; do
    .venv/bin/python -m scripts.continual.paired_departure_score "$i" "$((i+4))"
done
.venv/bin/python -m scripts.continual.paired_departure_summary
.venv/bin/python -m pytest -q tests/test_paired_departure.py
```
