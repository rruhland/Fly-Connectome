# CL1564 · What changes after the first rising image?

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/return_view.py) · [Results](results.json) · [Tests](../../tests/test_return_view.py) · [Motor experiment](../cl1568_return_motion/README.md)

**A first visible rise was enough to predict the side of the returning ball on all 15 clear cases in independent-sign simulation.** The simulation-trained regression improved over a constant velocity forecast there. On eight recorded Desk activations, constant velocity still predicted the later position more accurately. Adding a running correction helped on the consistent inward simulation and hurt during reversals.

## What is predicted

Use sideways ball displacement from paddle center, divided by the held ball radius in the side image. Predict this value five frame slots after the first observed minimum of the vertical gap. A slot counts even if its detection is missing. The target is a public measurement. It can be visible even if the ball subsequently leaves the paddle. A short flight can already be on another rebound. Score separately at the next visible low where available.

At activation use the last three available slots. At the first rise, require the first post-activation low below 3.8 radii confirmed by its next frame. Add the preceding displacement, changes in gap and sideways motion. The third version waits for another frame. Fit a separate linear displacement readout per event using ridge regression with a penalty of three on standardized slopes, training on [CL1442](../cl1442_renew_motion/README.md). There were 58 usable training views for the first rise. Compute each decision from its original prefix and verify that truncating there gives the same features. The updating version adds the mean earlier prediction error from this installation with one zero prior observation. First drops are identical to frozen. Reverse subtracts the same correction, and mean adds earlier observed displacement to current position.

## Development transfer

Mean absolute error in held ball radii. Grant, rise and next use frozen regression. Hold, velocity and online use the first rise. Show the intersection of usable predictions and labels across all three stages. Paired clocks and laws repeat releases.

| History | Matched / offered | Grant | Hold | Velocity | Rise | Online | Next | Median lead at rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Independent release and spin signs](../cl1410_free_drop/README.md) | 26/32 | 1.61 | 1.36 | .35 | .25 | .30 | .17 | 147 ms |
| [Direction reversals, fixed](../cl1555_flight_switch/README.md) | 19/24 | 1.84 | 1.30 | .32 | .26 | .30 | .15 | 138 ms |
| Reversals, combined | 19/24 | 1.84 | 1.30 | .33 | .27 | .31 | .14 | 132 ms |
| [Inward, even exposures](../cl1546_desk_span/README.md) | 13/16 | .95 | .83 | .43 | .36 | .30 | .20 | 122 ms |
| Inward, stamp-locked | 15/16 | 1.02 | .96 | .43 | .35 | .30 | .18 | 112 ms |
| [Recorded Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv) | 8/8 | 1.36 | 1.45 | .58 | .82 | .79 | .53 | Unknown |

The first rise was at least 100 ms before the second collision on 21/21, 16/17, 16/17, 6/11 and 7/12 matched simulated cases with a second impact respectively. One independent-sign offer and two per reversal panel never activated. Gaps and unreadable frames removed additional cases. Requiring another frame shortened the median lead on inward launches to 88 and 78 ms. These numbers exclude controller computation.

For targets farther than one radius from center, frozen got the direction right on 15/15, 6/6, 6/6, 3/3, 5/5 and 4/4 respectively. Constant velocity matched these sign counts in each panel. At the second visible low on Desk, velocity got 6 of 6 clear directions right versus 5 of 6 for frozen. At the *second visible low* frozen errors instead reached .92, .68, .59, .44, .76 and 1.18. Using a fixed-time prediction as the landing point would be inaccurate. On Desk, adding mean prior displacement to the position at the rising cue achieved .62 on the five-slot target, better than the updated simulation regression. The first recorded forecast missed by 1.69 radii. These public marks were collected under another controller with a small, selected sample. No measured physical hit, spin or movement benefit.

Run `python -m scripts.continual.return_view` in a disposable checkout with the output absent and the linked optical Git object present. CPU 1.35 seconds.
