# Can earlier camera frames predict an error in length?

Use all ordinary historical TT806 and TT811 shots with an estimated strike within 70 mm of the blade center. Estimate landing from the direct movement at +10 and a drag approximation. Learn residuals by recursive least squares. The additional observations measure departures from ballistic motion over five intervals through +10, including table bounce. Use a later outbound sighting before the net for training. Adjust it to the legal or failed range according to the public award. Missing and steep deflections can go unlabeled. Actual native fault causes enter the assessment only.

After TT775, the three subsequent historical panels contained 2,321 eligible attempts. There were 12 short faults, 19 long and five other faults. 2,228 optical targets were available. Risk is distance from a 77 cm landing depth. Charge a warning only for correctly directed short or long failures.

| Rule | Visible error in cm | Correct in top 2% | Correct among fixed alerts |
|---|---:|---:|---:|
| Physics | 19.11 | 12 | 15/66 |
| Current frame | 16.89 | 9 | 12/77 |
| Reset | 18.60 | 5 | 17/110 |
| Wins only | 16.90 | 9 | 9/50 |
| Faults only | 21.82 | 11 | 20/222 |
| Locked after TT775 | 16.91 | 10 | 12/61 |
| Carry | 16.87 | 9 | 13/77 |

**Stop the history readout.** Better mean prediction than reset did not translate to better warnings than the physical projection. Test whether the latter can actually change a shot before investing in a learning rule for that response. Historical study, 17.3 CPU seconds.

[Protocol](protocol.json) · [Summary](summary.json) · [Code](../../scripts/experimental/tt816_flight_history.py). Run `python -m scripts.experimental.tt816_flight_history run`.
