# TT1511 · Can the optical estimate distinguish two paddle settings?

On all four matched feeds the estimated rebound was higher for the firm setting than for the soft one. Median responses were **0.75887 firm** and **0.73276 soft**. The nominal setting yielded **0.76720** on this subset. These are effective estimates for this measurement procedure. The nominal value exceeding both variants cautions against interpreting the coefficients as a direct stiffness scale.

| Incoming feed speed (m/s) | Soft | Firm | Nominal |
| ---: | ---: | ---: | ---: |
| 1.9 | 0.736 | 0.762 | 0.768 |
| 2.1 | 0.744 | 0.787 | 0.737 |
| 2.4 | 0.730 | 0.756 | 0.775 |
| 2.6 | 0.714 | 0.755 | 0.766 |

The four intermediate [TT1510](../tt1510_gentle_feed/README.md) offers with −5 mm lateral offset were selected after nominal inspection. The simulator changes only the blade contact multipliers for stiffness, damping and friction using TT1320 and TT1295 values. Ball mass, air and motor remain at nominal TT29 settings. The two variants therefore differ from those full bounce environments. The learner sees only optical positions and encoders. Native incoming flight, impact location and incoming velocity matched across each triple. All eight new strikes yielded optical estimates and matched physical reissue. The experiment does not establish an improvement on subsequent drops.

[Settings and measurements](summary.json) · [Runner](../../scripts/experimental/tt1511_table_response.py) · [Reproduction commands](../tt1510_gentle_feed/README.md)
