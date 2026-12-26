# CL1246 · The calibrated player benefited from continued learning

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/response_match.cjs) · [Simulation](../../scripts/continual/response_match.py) · [Verification](../../scripts/continual/response_match_score.py) · [Tests](../../tests/test_setup_match.py) · [Results](results.json)

The player chooses the closest of six assignments of three previously learned pitch response curves and the original table response. This changes the prediction used to control movement. It never changes the physical joint addressing, encoder channels or movement limits. At the end of setup rebuild the chosen response from its prior and the 110 completed observations. All variants still use camera positioning advice, the calibration movement, and optical action learning from simulated bouncing. This tests a change of body in simulation.

For native order the complete observer state after setup matched the personal model exactly in every room, giving the same subsequent policy as [CL1244](../cl1244_body_cross/README.md). In exchanged order every player chose elbow, shoulder, wrist before the first drop, independently checked from the calibration commands. Test all 32 exchanged-order drops below, with four additional holds per condition. [CL1245](../cl1245_setup_match/README.md) provides matched alternatives. First and restored columns count pairs on the first and last two releases respectively.

| Response | Second | Through third | Through fourth | Total powered | First / 4 | Restored / 8 | Median run |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table | 29 | 15 | 1 | 47 | 2 | 5 | 1.5 |
| Unchanged personal | 26 | 14 | 1 | 44 | 1 | 5 | 1 |
| Three-way selection | 29 | 16 | 4 | 53 | 3 | 6 | 1.5 |
| Seven-way selection, freeze after setup | 28 | 13 | 2 | 45 | 2 | 5 | 1 |
| Seven-way selection, updating | 29 | 15 | 3 | 50 | 3 | 5 | 1 |

**Learning during play helped with the same starting model.** Updating gained a second on 123816, pairs on 123806 and 123828, and a powered fourth on 123828. No displaced second, pair or triple vs freezing. A net hit and a net pair remained outside the most favorable room. Matched rapid turns fell from 3.04 to 2.93/s and jerk per speed from 731 to 701/s². Best run four powered hits either way. Fourth speed on 123833 was marginal at 50.74 mm/s.

**Keep the original default.** Exact matching lost pairs 123812 and 123830 vs table, plus the total hit gain disappeared when the best room was removed. It increased matched rapid turns by 16% vs unchanged personal. All arms missed one start, with no held starts or sustained preparation flags. Selecting the closest actuator model did not reliably select the best behavior. No physical changes or rally test.

Run `python -m scripts.continual.native_batch response_match 0 1 2 3` and `python -m scripts.continual.response_match_score`. Python CPU 404.74 s generation and 95.17 s verification excluding Node and final comparisons.
