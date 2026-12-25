# CL1099 · One prior movement changed the opening, and better estimates did not predict better games

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/single_donor.py) · [Checks](../../scripts/continual/single_donor_score.py) · [Results](results.json) · [Tests](../../tests/test_single_donor.py)

Before each game the evaluator selected one of four [CL1057](../cl1057_body_crossover/README.md) movements from simulated bouncing, reissued on the table arm. Matching and opposite cases received the same commands with different encoder responses. The player received the resulting probability distribution mixed with 10% broad prior. No arm label, donor selection by the learner or eight-step preparation. Body evidence starts over each game. All four keep the CL909 acquired stroke and learn from camera evidence across starts. Locked holds the initial response belief fixed but continues tracking issued movements.

| Previous movement and updates | Returns | Median | Best | Opening gain MAE | Reference MAE ° | Opening jerk/speed | Full jerk/speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matching, online | 56 | 3 | 13 | .050 | .121 | 513 | 981 |
| Opposite, online | 70 | 5.5 | 14 | .487 | .285 | 1,221 | 1,018 |
| None, online | 48 | 3.5 | 11 | .247 | .164 | 594 | 990 |
| Matching, locked | 65 | 4 | 11 | .049 | .204 | 490 | 909 |

Gain error covers the first four active pitch writes. Reference error compares estimated and applied pitch references on the first 20 ticks from the first playable cue. Opening jerk/speed is the median and full-game jerk/speed the mean over starts, in s⁻². Each role made all twelve openings. Two initial unplayable serves were replaced for each role. No serves earned credit. Opponent replies were 56/56, 70/70, 47/48 and 65/65. The sole opponent miss preserved the streak. Every game ended on an arm fault.

## Interpretation

- Matching changed the first stroke command on every start versus opposite or none. Online and locked first differed one tick later. Reconstructed each donor from command and encoder tapes, checked beliefs and reference estimates throughout, and independently replayed all 48 games.
- Matching online beat no history by eight, falling to −1 after removing the largest gain. It lost 14 to opposite and nine to locked. The opposite advantage came from the first half and reversed in the second. Its opening jerk was over twice matching. No evidence that inappropriate experience is useful.
- Locked beat none by 17, seven without its largest gain. It lost two in the first half and gained 19 in the second. This passes the stated contrast, with a small reused sample and only four distinct donor movements. No reliable gain from continuing to adapt a good prior. Check matched arrivals before attributing the score differences to the local stroke.

These are 12 CL624 development starts disjoint from stroke training, with assisted optical inputs, synthetic drive changes and controlled continuity. They test reuse of joint evidence under a shared actuator model. They do not establish autonomous task switching, skill retention or milestone play.

Run `python -m scripts.continual.native_batch single_donor 0 1 2 3`, repeat with `4 5 6 7` to replay, then `python -m scripts.continual.single_donor_score` in the CL1065 environment. 1,032.43 recorded CPU seconds.
