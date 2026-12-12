# Realized contact coverage on the sampled workspace

Use the original [TT272](../../scripts/experimental/tt272_reachable_coverage.py) grid of 10 cm horizontal by 5 cm vertical cells supported by at least two sources of physically achieved SO-101 poses. Count actual ball centers at near contact in native placement records. Retain every missing contact as unknown. This measures realized strikes. It cannot measure every attainable ball flight, and the 67 reference cells are a sample of the workspace. Ignore the depth coordinate for this grid.

| Historical TT806 assignment or TT811 | Offers | No touch | Supported cells hit | With legal return | Compact median | Lateral median |
|---|---:|---:|---:|---:|---:|---:|
| TT775 | 974 | 3 | 29 | 26 | 54.5 | 9.5 |
| TT783 | 898 | 1 | 29 | 29 | 48.5 | 16.5 |
| TT786 | 1,019 | 0 | 29 | 26 | 47 | 10.5 |
| TT811 | 483 | 3 | 27 | 26 | 24.5 | 6.5 |
| Aggregate | 3,374 | 7 | 32 | 30 | | |
| TT358 six mixed starts | 72 | 3 | 31 | 31 | | |

Only six of 3,278 returns were struck below 1.00 m. None of 3,367 touches reached 1.18 m. The contacts ranged from −37.7 cm to +36.8 cm horizontally, and 105 legal strikes were beyond ±30 cm. Even counting all seven unknowns in new cells would leave much of the reference grid unobserved. In six earlier TT358 mixed starts the previous planning controller struck five legal returns above 1.25 m. Those starts have different openings, opponent and near policy. These numbers are for exact contact, unlike the timed flight patch measure in the earlier 56-game report.

The TT811 opponent answered nearly every legal return. Its broader coverage remains unproven. Preserve that opponent for comparison and test physically broader practice. On TT811 the lateral assignments contributed 94 legal returns and no streak reaching 30. The compact assignments supplied both zeros and all five reaching 30.

[Summary with grid cells and hashes](summary.json) · [Code](../../scripts/experimental/tt815_actual_workspace.py). Run `python -m scripts.experimental.tt815_actual_workspace run`.
