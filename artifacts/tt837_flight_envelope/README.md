# Four historical blocks of twelve online games

Keep TT806 as the developmental reference. The combined net lift and endline brake gained 339 returns but the median fell slightly. Two first assignments alone gained 355. The pilot missed its extension threshold. The same 48 launches were already used for research. No fresh assignment spent.

| Motor | Median | Lateral | Compact | Reached 30 | Zeros | Returns |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 16.5 | 9.5 | 37.5 | 17 | 3 | 1,565 |
| Combined | 16 | 9.5 | 44.5 | 18 | 3 | 1,904 |

The clock kept learning within each block from its assigned start. There were four net first-change rescues across 28 changed games. TT478 answered 1,897 of 1,904 legal returns (99.63%). All 48 streaks ran to arm fault. Saved records consumed 2,149 CPU seconds excluding setup, verification and reporting.

## Independent command replay

The [verifier](../../scripts/experimental/tt837_witness.py) reconstructs the policy and online memory, reissues commands under native physics, checks events, placements and scoring, and measures CAD clearance at each substep and final state. Both are historical development witnesses. Neither replaces the [fresh online 148](../tt786_fresh_clock/VERIFIED.md).

| Assignment | Prior faults / wins | Legal | Opponent replies | Controls | Samples | Nearest |
|---|---:|---:|---:|---:|---:|---:|
| [3870](witness-0-00.json.gz) | 0 / 0 | 305 consecutive | 305 | 29,155 | 233,237 | 11.28 mm |
| [4476](witness-1-00.json.gz) | 24 / 707 | 39 + 156 | 194 | 18,807 | 150,447 | 14.98 mm |

On 4476 an opponent miss preserved 39. The next serve added zero. The arm reached 195 before its own failure. The 305 on 3870 differs from the previous TT811 comparator's 250 + 55.

[Protocol](protocol.json) · [Pilot](pilot.json) · [Controller](../../scripts/experimental/tt837_flight_envelope.py). Use the handoff environment. Run `python -m scripts.experimental.tt837_flight_envelope 0 12` through block 3, then `report 12`. Verify with `python -m scripts.experimental.tt837_witness 0 0` and `1 0`. Reissue consumed 433 and 305 CPU seconds respectively.
