# CL430 · Earlier movement recovered the cost of delay but lost ordinary wins

[Plan](PROTOCOL.md) · [Capture](../../scripts/continual/anticipatory_cuts.py) · [Movement](../../scripts/continual/anticipatory_path.py) · [Native comparison](../../scripts/continual/anticipatory_trials.py) · [Audit](../../scripts/continual/anticipatory_score.py) · [Results](results.json) · [Tests](../../tests/test_anticipatory_path.py)

Replay CL387 and CL410 from serve and capture the physical start at the earlier public observation. The ordinary player made no movements between the early and ordinary cues. Median lead eight cycles (133 ms), middle half five to ten, full range zero to thirteen. The 40 opening shots and 96 subsequent opportunities form a historical panel. The game, subsequent camera packets and opponent would need regeneration after a changed movement in live play.

Project the ball to depth .11 with a constant initial acceleration estimated from velocity, gravity and drag. Use the CL404 observer on the result. A running ridge fit learns a correction to the six forecast coordinates and remaining time to the usual cue. Each previous flight teaches from every usable pre-cue frame paired with the actual later public estimate. Score before writing. Reset clears at each launch. Frozen uses a fit from the other panel. Future supplies the eventual forecast and remaining time during valid pre-cue observations, for diagnosis only.

Read the learned five-joint trajectory again as frames arrive, stretch or compress its early portion according to available time, and bridge the difference to previously issued quantized references. At the usual cue all use the actual forecast. Wait stays still until then. Supply the delay to each arm, including wait. This is an assisted motor comparison. Test stable legal returns under both ±1 mm changes as well as the original award.

| Controller | Ordinary legal / stable | 100 ms delay legal / stable | Delayed A / B legal | Saved / displaced with delay |
|---|---:|---:|---:|---:|
| Wait | 96 / 82 | 77 / 56 | 42 / 35 | 0 / 0 |
| Project | 88 / 78 | 96 / 84 | 55 / 41 | 24 / 5 |
| Online | 88 / 79 | 96 / 84 | 55 / 41 | 24 / 5 |
| Reset | 87 / 78 | 96 / 83 | 55 / 41 | 24 / 5 |
| Frozen | 89 / 80 | 94 / 84 | 54 / 40 | 24 / 7 |
| Future | 89 / 80 | 95 / 82 | 54 / 41 | 23 / 5 |

**Stop unconditional preparation and this regression.** The learned and projected policies earned the exact same legal wins under each delay. With ordinary vision they saved three and displaced eleven. The entire net cost was on later balls. With delay, opening legality rose from 30 to 36 and later from 47 to 60 for both. Even future information lost seven ordinary wins net. The next integration [CL431](../cl431_phase_preview/README.md) tests whether learned visual age can identify when early motion is needed.

Recomputed all commands and checked the two wait arms against CL425 including the side of every award and every contact. Under CL161 settings run modules via `python -m scripts.continual.native_batch anticipatory_cuts 0 1 2 3`, repeat with `anticipatory_trials`, then run `python -m scripts.continual.anticipatory_score`. Capture and 3,504 branches used 225.52 and 140.24 worker CPU seconds respectively, 89.25 and 59.13 s elapsed. Timing excludes scoring. The primary designed and ran this study.
