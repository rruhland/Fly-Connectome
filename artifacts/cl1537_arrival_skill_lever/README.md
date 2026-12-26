# CL1537 · How much can a longer moment arm add?

[Protocol](PROTOCOL.md) · [Mechanical calculation](../../scripts/continual/arrival_skill_lever.py) · [Results](results.json) · [Tests](../../tests/test_arrival_skill_lever.py)

## Contact point and posture

[CL1532](../cl1532_arrival_skill_alternative/README.md) found a deficit in periodic vertical speed at .62. The center speed includes rigid movement and flex driven by movement of the center. At a signed distance r metres along the shaft from the center, give the contact point the full extra rigid speed of a level paddle. For measured pitch rates in radians per second, the additional vertical velocity is

    −r × (shoulder rate + elbow rate + wrist rate).

This is favorable alignment of the pitch axis with the lever. The off-center term gets **no additional flex**. Keep roll and pan fixed. Compare the settled activation reference and the kinematic Jacobian at zero trim. The original activation bounds stay in force in both calculations. Retain the 34-count travel bounds, eight counts per exchange and four counts per change of step throughout the cycle. Give the arm any real-valued periodic pitch commands satisfying these constraints. Evaluate every native phase over periods 6–18 reads at 30 Hz.

For the alternate posture, allow every link in the fitted geometry to contribute its full length horizontally. Combine the two roll-dependent coefficients by their Euclidean norm before bounding the last link. The largest possible center moment arms from this construction are 491, 373 and 238 mm, vs 276–285, 305–311 and 238 mm at the actual settled references. In that hypothetical, changing center leverage also changes the drive of the same flex modes. We have no evidence that those modes would persist at a changed posture.

An additional upper bound allows either sign for every center lever independently. At any fixed sample the filtered reward in speed is linear in the lever and contact offset, for any one motion. Maximizing over motions gives a convex function of those two lengths. Its maximum over a rectangle occurs at a corner. Reflecting a periodic position tape about the midpoint of its allowed range negates its velocity even with asymmetric travel. Thus only two corners per axis are needed. Maximize independently per joint, even allowing conflicting signs of the contact offset across joints, then sum at that common sample. This bounds any **fixed** longitudinal offset within 76 mm in the stated vertical model.

## Even the rim falls short at the existing posture

For a level vertical repeat lasting N reads, required lift is 9.81 × N/60 × (1 − .62)/(1 + .62) m/s. Entries are the best percentages of that requirement under exact timing unless marked as a window. Every cell takes its own best period. Positive offsets add reach. At 66 mm the remaining radial clearance is 10 mm. The rim leaves no margin.

| Prefix | Settled −66 mm | Settled +66 mm | Settled +76 mm | Zero trim +76 mm | Full link lengths +66 mm | Full lengths +66 mm, ±½ read |
|---|---:|---:|---:|---:|---:|---:|
| 151901 | 72.1 | 92.4 | 94.0 | 93.7 | 112.7 | 108.1 |
| 151910 | 66.7 | 82.9 | 84.3 | 84.6 | 110.8 | 107.5 |
| 151919 | 74.8 | 95.7 | 97.3 | 98.3 | 118.2 | 111.1 |
| 151928 | 60.5 | 77.3 | 78.6 | 78.4 | 102.2 | 98.2 |

Both ends of the longitudinal diameter fell short for the current posture and the zero-trim control. By convexity that also excludes every intermediate fixed offset in this approximation. The smallest deficit at the existing reference is only 2.7% and could be sensitive to omitted dynamics.

**Posture could matter, but this extreme gives little margin.** At full lengths and +66 mm the best periods are 14, 17, 13 and 17. The fourth setup failed the timing window even there. For each period missing the exact speed, the window cannot pass and was skipped. At 6–12 reads, even the independent-sign upper bound through the rim reaches only 90.7%, 63.8%, 117.7% and 70.3%. Only 151919 passed with full lengths and +66 mm by 12 reads, reaching 104.4% over the window at period 12. No measured grip or camera result validates a horizontal posture.

Treat a pose as a separate research question. Before fitting another motor, check whether reachable public reference poses preserve a level face, camera visibility and lateral margin while increasing the **measured** lever. The extreme angles may be incompatible with all three, and the long flights require much more height and time. No new pose was commanded. These are local linear calculations with fixed center flex laws, no reversal perturbation, no rolling, no moving contact location, no steering, and no change to any training or evaluation player. They leave finite runs from an energetic first drop open.

## Reproduce

From a disposable checkout with the generated results file absent, one numerical thread and SciPy with HiGHS. The calculation used 62.65 CPU seconds including reaped children, excluding inspections and tests.

```sh
.venv/bin/python -m scripts.continual.arrival_skill_lever
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_arrival_skill_lever.py
```
