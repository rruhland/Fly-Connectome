# CL692 · A different setup helped as much as the same one

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/second_encounter.py) · [Verifier](../../scripts/continual/second_encounter_score.py) · [Evidence](results.json) · [Tests](../../tests/test_donor_precision.py)

Start from the pooled CL641 table experience used in CL683. Reconstruct each first drop's motor updates from its public observations and issued commands. The new releases change drift and height. The two rigs have different camera placement, one with a stored negative example. Release 0 and 3 omit the first detection. The optics update within each release and reset between them. No outgoing targeting or rise request. The task retains the supplied alignment, encounter plane and table-trained response.

| Joint memory at entry | Flights | Total |
|---|---|---:|
| Reset to table | 8 3 8 13 | 32 |
| Prior drop, same apparatus | 9 5 10 11 | 35 |
| Prior drop, different apparatus | 8 10 7 16 | 41 |
| Same apparatus coefficients alone | 8 15+ 9 5 | 37+ |
| Same apparatus precision alone | 8 3 3 11 | 25 |
| Freeze table motor | 7 3 3 10 | 23 |
| Cold inverse | 6 7 5 4 | 22 |

Only the coefficients-only second trial reached the six-second limit. The two carry arms first changed every release at cycle 12. Same-setup carry gained on three releases and lost two flights on the last. It fell short of the different-setup control. Exposure histories also differ in duration. Stop assuming unrestricted carry identifies body-specific information. [CL693](../cl693_conditional_return/README.md) checks table retention after the first drop.

The reset arm updating its inverse gained nine flights over joint-frozen with zero losses. Neither had drop experience before these trials. This was a secondary finding. See [CL694](../cl694_encounter_repeat/README.md) for the prespecified repeat and timing.

With the same local simulated wrist profile run `python -m scripts.continual.native_batch second_encounter 0 1 2 3` then `python -m scripts.continual.second_encounter_score`. Primary implementation and verification. CPU 422.38 s.
