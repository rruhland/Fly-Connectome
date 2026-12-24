# CL843 · Correcting the forecast time with the supplied exposure age gained three pairs

[Protocol](PROTOCOL.md) · [Diagnostic](../../scripts/continual/clock_ceiling.cjs) · [Reissue](../../scripts/continual/clock_ceiling.py) · [Results](results.json) · [Checks](../../tests/test_clock_ceiling.py)

**The actual simulated exposure age is privileged.** This diagnostic supports a test of age learned from earlier movement, [CL844](../cl844_ready_clock/README.md). The supplied timing condition is not a deployment result.

## Eighteen CL834 offers, six waits per condition

| Assumed age | Active second | Pairs fast / slow | Through fourth fast / slow | Active / in band | Edge / settled / open | Speed °/s | Jerk per speed s⁻² | Reversals / moving s | After expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 33.3 ms | 11 | 7 / 2 | 6 / 1 | 38 / 12 | 6 / 6 / 6 | 14.84 | 706 | 17.07 | 1.74 |
| Constant 50 ms | 15 | 6 / 5 | 6 / 2 | 46 / 15 | 4 / 7 / 7 | 13.99 | 624 | 16.68 | 1.40 |
| Supplied 40 or 60 ms | 14 | 7 / 5 | 6 / 4 | 49 / 19 | 5 / 6 / 7 | 14.75 | 613 | 16.06 | 1.30 |

The true-age arm gained pairs on 83411, 83416 and 83418. It gained through fourth on 83405, 83411 and 83416. No displaced pair or fourth vs either alternative. Compared with 50 ms it gained one pair on 83409 and two runs through fourth on 83405 and 83416. Two common activation misses, no early or held activations. All score windows end at two seconds. The same five contacts in a row was the best run so far for each arm. No final streak conclusion.

Use the original [CL834](../cl834_crossed_desk/README.md) visual estimate and preparation, current encoder updates and the four CL758 filters. Correct each new fitted encounter time by 1/30 second minus the supplied age. This changes the time available in the readout and the assignment of optical credit. Keep received timestamps, permission, expiry clock and exposure rendering untouched. The underlying profile also changes gain and shutter. This comparison does not isolate the effect of a sensor change. It asks how much value a different forecast origin could have within the same sensor conditions.

Measured motion medians generally improved, though worst single-offer jerk per speed was 967, 1082 and 1003 respectively and the maximum reversal count increased from 33 to 36 under exact age. CL834 assumptions including nominal grip apply. Use CL829 settings and run `python -m scripts.continual.clock_ceiling` followed by `python -m pytest -q tests/test_clock_ceiling.py`. About 156.38 Python CPU seconds excluding Node.
