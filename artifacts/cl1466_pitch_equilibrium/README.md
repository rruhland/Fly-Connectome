# CL1466 · Can a learned joint equilibrium keep the ball centered through successive lifts?

[Protocol](PROTOCOL.md) · [Readout and physical forks](../../scripts/continual/pitch_equilibrium.py) · [Tests](../../tests/test_pitch_equilibrium.py) · [Results](results.json)

**Reject the equilibrium shift.** On the livelier online history it gained two powered hits, displaced nine and lost the first offer of one setup. It preserved all powered seconds on the original surfaces but lost their only triple. The ball often left the second strike with less sideways speed. Even choosing the most vertical departure in hindsight among 125 alternatives that preserved each powered second cost two hits on each online panel.

## Test

[CL1442](../cl1442_renew_motion/README.md) drove the three pitch references through each predicted encounter. [CL1456](../cl1456_handle_reach/README.md) tried reaching under the first rebound. Here the same three joint references move about a new equilibrium from the first observed rebound through every subsequent strike. The intent is to change the next lateral impulse and retain the bias during later lifts. Equal offsets also affect blade height, response and timing.

After an observed descent, use two marks beginning with the first rising side mark above .28 m/s during allowed motion. Estimate lateral speed and return position from their difference, gravity, a 40 ms exposure age and a 26 mm plane. A second observed flight supplies a lesson on the lateral velocity increment through the intervening strike. Average earlier lessons in this installation with two zero examples. For the current cue, oppose the sum of observed speed, estimated increment and .35 of the estimated return displacement per .25 s. Use a .04 m/s dead band and .6 of the angular change implied by 2.7 m/s normal impulse, split equally among the joints. Limit the bias to ±14 counts and ramp by four counts per exchange before joint limits. Preserve both 34-count limits, eight counts per exchange and the original expiry.

Use all [CL1458](../cl1458_support_hold/README.md) physical prefixes for four rooms of eight releases and one inactive hold in each history. Both surface sets and both arm profiles reuse the launch seeds. Each release starts with lessons from **earlier unedited camera records**. The current fork cannot affect its own correction, later proposals, arm memory, expiry or the following release. This isolates the value of earlier lessons on a common history. An edited player with new observations could behave differently. No new inverse model, neural training, live arm or table tests.

## Scores

Require paddle speed above 50 mm/s and rise at least 45 mm on each consecutive strike starting with contact two. A pair requires three contacts and a triple requires four. Online and frozen describe the underlying CL1442 **arm** learner. The new camera memory reads earlier observations on both.

| Surface and arm | Unchanged | Zero memory | Learned | Wrong lesson sign | Reverse whole correction | Learned gains / losses vs unchanged | Learned pairs / triples |
|---|---:|---:|---:|---:|---:|---:|---:|
| Livelier online | 41 | 32 | 34 | 30 | 40 | 2 / 9 | 12 / 4 |
| Original online | 25 | 23 | 24 | 23 | 23 | 0 / 1 | 7 / 0 |
| Livelier frozen | 39 | 34 | 35 | 31 | 32 | 1 / 5 | 11 / 6 |
| Original frozen | 20 | 21 | 21 | 22 | 17 | 1 / 0 | 6 / 0 |

- The readout found a first rebound on 31 of 32 offers in each row and a second usable flight on 21, 21, 20 and 17 respectively. Memory gained three hits and lost one relative to zero memory on livelier online, gained one on original online and livelier frozen, and tied on original frozen. All first-offer commands in the learned and zero-memory comparison matched by construction. Learned medians were 1, 1, 1 and 0. No learned run reached four.
- Livelier online went from 5 / 7 / 14 / 15 hits per room to 2 / 7 / 13 / 12. One opening offer, 142001, lost its powered second. The original online history lost the third point of 142033. On the livelier history that same release went from three to zero. Reducing second sideways speed can sacrifice lift. On 142006 it fell from 346 to 247 mm/s while upward paddle speed dropped from 129 to 43 mm/s. On 142025, reducing sideways speed from 276 to 196 mm/s moved the third crossing from 91 to 71 mm and gained a pair.
- On the 18 and 16 online releases where all five choices powered contact two, mean absolute sideways exit speed fell from 124 to 113 and from 129 to 109 mm/s. With ±10 mm error on the current lateral marks, learned livelier scores were 35 / 34 versus unchanged 41, original 24 / 24 versus 25. With −1 / +1 rad/s change to launch x spin, learned livelier 32 / 35 vs unchanged 36 / 41, original 23 / 26 vs 23 / 25. The latter stress adjusts first-flight lateral marks by the elapsed change in departure velocity, preserving exposure, dropouts, height marks and factual previous lessons. It does not rerender images.
- Over exactly matched active writes on all five axes, rapid issued reversals per second went from 2.27 to 2.53 on livelier online and 4.36 to 3.46 on original online. Mean squared changes of step in counts² went from 10.32 to 10.46 and 9.02 to 8.80. Total absolute travel fell from 13,954 to 13,141 counts and 8,248 to 7,729. These are command measurements. No claim about measured settling or physical smoothness.

## What a perfect choice could recover

At that same public cue, allow each pitch joint a sustained offset of −16, −8, 0, 8 or 16 counts. Select by outcome separately per release. The common subset has five choices, the zero-sum subset preserves the sum of the requested offsets before clipping. For spin robustness choose one offset vector maximizing the **minimum** score over −1, 0 and +1 rad/s. This differs from choosing an action separately for each spin.

| History | Original | Common | Zero sum | Independent | Robust original / independent |
|---|---:|---:|---:|---:|---:|
| Livelier online | 41 | 46 | 47 | 52 | 35 / 45 |
| Original online | 25 | 26 | 26 | 26 | 23 / 23 |
| Livelier frozen | 39 | 42 | 42 | 43 | 33 / 43 |
| Original frozen | 20 | 22 | 22 | 23 | 17 / 20 |

The first nine-choice common menu with four-count spacing earned the same totals as five common choices. On livelier online, independent selection gained no additional powered second. It raised pairs from 13 to 15 and triples from seven to ten, with six runs reaching four hits and only two surviving both spin changes. Six of eight single-hit offers and three of six exact pairs could never improve within this menu. On original online, none of ten singles or six exact pairs could improve. Only 142004 gained a powered second, and that gain disappeared under the spin criterion.

An alternative preserving a powered second and reducing absolute sideways velocity existed on every one of the 21 and 17 online powered seconds. Among those alternatives a higher score was available on eight and zero. Minimizing sideways departure speed while preserving each original powered second earned 39 and 23 vs 41 and 25 on those same subsets. A one-step direction target misses later height and arrival constraints.

## Could one shift transfer?

Only the unchanged action among all 125 preserved every score on each online panel, even just on the observed spins. Livelier frozen admitted two actions on observed spins and only unchanged across all three spin values. Original frozen admitted 25 and 18 respectively. On that last history the best one-size shift preserving all scores at all three spins gained two factual hits.

Choose on three rooms and apply to the fourth, withholding all its offers. Require no displaced score on any training spin, maximize training hits and break ties by smaller movement norm then ascending offsets. On livelier online this always returned unchanged. On original online it earned 22 vs 25 with no gains. On frozen histories it tied 39 on livelier and lost two on original for 18. There is no evidence here for a reusable constant equilibrium. The more promising opportunity is a context-dependent choice that protects the next **powered** strike while accounting jointly for arrival time, outgoing direction and the following lift. Even this opportunity looks small on the original surfaces.

## Checks and rerun

The sliding solver matched 1,052 archived contacts in 384 original and perturbed branches within 2.3 × 10⁻¹³. The scoring pass checks first impacts, references and expiry. Counts include every active release. All 16 archived holds were inactive. Earlier pilot and expanded results matched after adding the cross-room analysis. The selected menu comparisons use privileged outcome information in diagnostics only.

Run from the repository root with the project environment and single-threaded numerical libraries.

```sh
.venv/bin/python -m pytest -q tests/test_pitch_equilibrium.py
.venv/bin/python -m scripts.continual.pitch_equilibrium
```

Six tests passed. The saved run took 20.90 CPU s including compiler children. The earlier two pilot passes used 8.08 and 19.18 CPU s. SHA-256 pins in the result cover 43 inputs and code files. Rerunning replaces timing.
