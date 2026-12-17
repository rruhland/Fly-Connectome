# CL429 · Known timing did not recover a single additional opening

[Plan](PROTOCOL.md) · [Replays](../../scripts/continual/first_response.py) · [Score](../../scripts/continual/first_response_score.py) · [Results](results.json)

Start at the physical serve of the first playable offer in each CL428 carry game. Reissue the complete command prefix up to the original trigger packet's acquisition time and verify the encoder reading and earlier event digest. Replay the actual commands including recovery until the award or fault. Verify events against the logged game. In alternative runs start CL425's quantized direct movement either immediately or after the same lag, holding at the end of the command array. Use the identical camera observation, earlier than its logged delivery only in the zero latency diagnostic. For launch 15030 no playable opening arrived on the first feed. Start the diagnostic from the unpaid replacement 14081.

| Timing intervention | Contact | Legal | Per block, 8 / 4 / 0 / 8 cycles |
|---|---:|---:|---|
| Actual carry commands | 14 | 11 | 2 / 2 / 4 / 3 |
| No observation delay | 16 | 14 | 4 / 2 / 4 / 4 |
| True delay supplied | 14 | 11 | 2 / 2 / 4 / 3 |
| Same delay, no compensation | 13 | 6 | 0 / 2 / 4 / 0 |

The same eleven wins survived with exact age and no extra wins appeared. Removing the queue recovered 12352, 14600 and 14081, all with eight-cycle delays. Two missed contact with the queue and one landed short. On 5586 and 4732 even the immediate shot landed on the arm's half. The uncorrected late start happened to help 5586 while displacing six other wins. All four instantaneous attempts on the zero delay block have identical outcomes across the three diagnostic settings.

**Close the timing pilot.** Both preregistered thresholds failed. These opening results support a cost of waiting for a particular packet even when its age is known. They do not establish a general physical limit. The paired arms change the actuation profile and the diagnostic arms hold after the motion. Earlier visual action would need separate testing. Only first offers, with development exposure through the shared CL428 roster. No new games credited.

Use CL161 settings. Run `python -m scripts.continual.native_batch first_response 0 1 2 3` then module `scripts.continual.first_response_score`. The 64 opening branches cost 130.05 worker CPU seconds in 88.09 seconds elapsed, partly concurrent with the last CL428 live worker. All nominal and counterfactual events are recorded in the four case files.
