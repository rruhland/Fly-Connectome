# Did the short-rally curriculum change what the arm retained?

On 16 held releases, the short-practice learner went from **110 to 158** legal arm returns after 32 full games of online learning. The unrestricted-practice learner went from **130 to 86** after the same full-game assignments. Each had received 294 actual balls before the 32-game continuation. Both learners were frozen during each evaluation and saw identical assigned starting releases and opponent draw streams. [Assignment](protocol.json) · [Complete paired results](results.json)

| Earlier practice | Additional full games | Arm / opponent | Median | Zero | At least 5 | At least 15 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short points, capped at three returns | 0 | 110 / 126 | 5.5 | 1 | 10 | 1 | 19 |
| Short points, capped at three returns | 32 | 158 / 174 | 9 | 1 | 10 | 3 | 27 |
| Unrestricted points | 0 | 130 / 146 | 5.5 | 1 | 8 | 2 | 28 |
| Unrestricted points | 32 | 86 / 102 | 6 | 1 | 9 | 1 | 18 |

![Two-stage scores and per-release contrasts across the two real teaching histories](held-learning.png)

The 92-return difference between the two changes amounts to 5.75 additional returns per held game. Nine releases favored the change from short practice, six favored the other change and one tied. A paired release bootstrap gives a 95% interval of +0.19 to +11.25 returns per game. That interval describes variation over these 16 test releases. There is one chronological training history per curriculum. The design does not estimate variability across independent repetitions of those histories. The ordinary comparison was commissioned after the short learner's result was known.

At the final test age, both arms scored on all 16 common incoming balls that either returned, and both missed one other common ball. Later differences arose after altered successful movements changed the rally. Short practice initially favored reaching five while unrestricted practice had the higher total. After the full-game continuation, the short-origin advantage came chiefly from sustaining longer rallies.

The ordinary motor bank at game 32 was reconstructed by replaying the actual earned-fragment insertions between its saved game-24 and game-36 banks. Every intermediate before/after digest and fragment tag matched the original, and only movements earned through game 32 entered the frozen learner. [Reconstructed game-32 bank](ordinary-32.npz) · [Ordinary frozen game-32 test](after.json.gz) · [Original short learner and exact within-rally controls](../tt211_open_short_scaffold/README.md) · [Continuation to 96 games](../tt230_sustained_short_origin/protocol.json)
