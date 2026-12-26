# CL1545 · Can experience tell the arm when to change its opening?

[Protocol](PROTOCOL.md) · [Learner and replay](../../scripts/continual/opening_advantage.py) · [Action values](results.json) · [Tests](../../tests/test_opening_advantage.py)

**The flight lesson changed five decisions in 24. Its only effect on the score was to lose a pair.** This is a negative transfer result on familiar simulated setups. Reject the selector. Keep the practiced controller.

## Learn from paired effects

Take all 32 [CL1513](../cl1513_paired_lift/README.md) development releases with 20 distinct launch IDs. For each, compare shifting the early direct motor's time input by −1.5, −.75, 0, .75 or 1.5 exchanges at 30 Hz. Resume the public clock at the first optical revision. Apply [CL1528](../cl1528_stopping_room/README.md) braking for every option throughout. Cap changes of pitch step at seven until the period handover and four afterward during active movement. External expiry still holds immediately. On 74 of 280 candidate tapes that abrupt hold changed a pitch step by more than four counts, at most eight. This is an existing stop exception and a limitation for motion smoothness. The original activation and permission are fixed. The launch, arm and object settings only enter the simulation. The actor has prior bounce practice.

Grade the mean of six [CL1517](../cl1517_contact_budget/README.md) spin and arm conditions. Add .1 times each of the next three rises in units of 60 mm capped at 1.25 to the powered hit count. Subtract .008 times the mean squared change of pitch step. Train ridge regression with penalty three on differences from zero shift for that same drop. This cancels rewards independent of the action on that release. No derivatives or backpropagation.

Choose the predicted best offset at the first authorized decision. Use the current optical horizon and speed, mean activation reference, earlier measured response of each joint, and the preceding observed first rebound ratio and estimated second rise with availability flags. Masking explicit memories in the selector retains the base player and the public arm reference, which by itself distinguishes these four familiar setups. Overwrite the latter two observations after every completed release including missing marks. No later outcome or alternate motion enters the decision.

## Disjoint launches on the same four installations

Reconstruct the unedited archived player and contacts on all 56 training and evaluation prefixes. Use [CL1521](../cl1521_preload_feedback/README.md) base camera marks, expiration, pan, roll and cumulative encoder lessons for the 24 held launches in .62 → .84 → .62 order. This estimates each intervention conditional on the archived past. The new actions have no effect on the later observations used by the actor. Live play could differ.

| Decision | First | Opening / switch / restored | Hits / pairs / triples | Ordinary contacts | Rapid measured turns |
|---|---:|---:|---:|---:|---:|
| Full history | 4 | 7 / 9 / 7 | 23 / 2 / 1 | 82 | 20 |
| Mask previous flight | 4 | 7 / 10 / 7 | 24 / 3 / 1 | 83 | 19 |
| Also mask selector arm memory | 4 | 8 / 8 / 8 | 24 / 4 / 0 | 81 | 22 |
| Mean training advantage | 3 | 7 / 9 / 8 | 24 / 4 / 1 | 78 | 27 |
| Zero shift with brake | 4 | 7 / 9 / 8 | 24 / 4 / 0 | 86 | 24 |
| Original CL1442 | 5 | 9 / 9 / 8 | 26 / 6 / 0 | 87 | 25 |
| Best of five per release in hindsight | 4 | 8 / 12 / 8 | 28 / 6 / 1 | 88 | 27 |

Scoring starts at the second contact and stops after the first failure to exceed 50 mm/s lift and reach 45 mm rise, or at expiry. Ordinary contacts include the initial drop and lower hops before expiry. Holding all references at activation still gave **88 ordinary contacts and zero powered hits**. Thus a higher raw contact count can simply reflect diminishing rebounds. Measured rapid turns span all five joints with a 3°/s floor and at most three exchanges between turns in the simulated responses through the last active command. Mean issued travel was 18.34° full history vs 18.18° zero shift. Mean measured jerk divided by speed was 546 vs 562 s⁻².

Offsets 0, +.75 and +1.5 tied for best fixed nominal count at 24. The triple on 151903 also occurred using mean advantage and masked flight history. The full selector displaced 151931 and 151933 vs zero shift. The optical lesson alone lost 151931. All tested offsets lost the archived pair on 151901, and only one of the four possible individual gains vs zero shift came on weaker releases, the recovered pair on 151929. No further offset sweep.

Run `python -m scripts.continual.opening_advantage` with the output absent, C++17 and one numerical thread. 6.70 CPU seconds including children, plus 5.15 for a prior identical comparison without the expiry check. No hardware or qualifying play.
