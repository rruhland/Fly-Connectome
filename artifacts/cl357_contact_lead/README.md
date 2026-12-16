# CL357 · Delayed vision can still warn of a future paddle contact

[Protocol](PROTOCOL.md) · [Public geometry and audit](../../scripts/continual/contact_lead.py) · [Scores](results.json) · [Reconstruction tests](../../tests/test_contact_lead.py)

On [CL356](../cl356_packet_age/README.md) the correction improved aggregate three-tick position error on the final twelve table starts. Sol 6.2 high event_challenge independently identified the role of stationary table bounces. The primary reproduced the split, keeping native events exclusively in scoring. Between the frame timestamp and the decision time, 185 pairs containing one table bounce contributed 15.13 m of the 22.16 m reduction summed over 2,762 valid pairs. The 47 pairs containing one learner-blade contact cost .098 m. Of 395 large velocity changes, 238 had no corresponding event in this interval. Across the first 20 valid predictions per wrist drop, 12 actual paddle-contact intervals saved .055 m while the other 68 lost .475 m. Reconstructing the current state can reward a correction after an impact has occurred.

**Separate test of advance warning.** At each tick take a ball observation three ticks old and the latest two encoder poses. Use the same prior optical geometry and mount calibration as CL319. Compare their motion in a blade-relative frame. The construction draws on [Sanchez-Gonzalez et al., ICML 2020](https://github.com/google-deepmind/deepmind-research/blob/master/learning_to_simulate/learned_simulator.py#L118-L172) for relative displacement, boundary distance and motion history, and [Drake](https://github.com/RobotLocomotion/drake/blob/master/multibody/plant/discrete_update_manager.cc#L693-L720) for contact-point relative velocity and the surface frame. Both implementations were inspected. No learned graph network, simulator contact feature or planner is used. The independent reviewer also found a benefit of moving geometry with a different two-tick difference and fixed orientation.

Compare a stationary face, a face extrapolated from the change in its center and normal, and a simple .18 m proximity trigger. Predict a hit strictly more than two ticks and up to five ticks ahead. Compare each decision to the native impact time. Multiple warnings per hit are possible. Invalid origins count as silent. Four of 138 positive wrist windows had missing inputs.

| Inputs | Sensor model | True / false / missed ticks | Precision / recall | Distinct contacts warned |
|---|---|---:|---:|---:|
| All table | Moving | 156 / 0 / 57 | 100% / 73% | 62/71 |
| Last 12 games | Moving | 57 / 0 / 24 | 100% / 70% | 22/27 |
| Last 12 games | Stationary | 34 / 10 / 47 | 77% / 42% | 21/27 |
| Last 12 games | Proximity | 6 / 143 / 75 | 4% / 7% | 6/27 |
| Wrist drops | Moving | 111 / 6 / 27 | 95% / 80% | 46/46 |
| Wrist drops | Stationary | 109 / 7 / 29 | 94% / 79% | 46/46 |
| Wrist drops | Proximity | 134 / 716 / 4 | 16% / 97% | 46/46 |

Both disk models reached every first wrist contact. Neither gave a false alarm within three ticks after a hit. The 46 wrist contacts include hits whose next completed flight falls outside the observation window. The test concerns existing trajectories. It does not show a learned advantage, a better shot or actual camera throughput. Proceed to [CL358](../cl358_cycle_authority/README.md).

Run `python -m scripts.continual.contact_lead` under CL161 settings in a scratch checkout. Worker CPU 1.96 seconds.
