# Verified 101-return online streak

[Carry game 0](carry-00.json.gz) on historical compact assignment 4476 lasted **101 legal returns** in a single point. TT478 physically answered all 101. The arm then returned onto its own half, ending the streak. There was one normal opening serve, no restart and no hidden relaunch. This is a historical result. It does not establish performance on a fresh roster or transfer from an earlier game.

## Independent checks

* [Native command replay](witness-00.json.gz) started with the assigned serve and opponent seed and reissued all 9,763 signed six-channel commands with the near policy, camera and learning removed. Native events and placements matched exactly. The 162.7125 s point yielded 102 incoming offers, with 30 left, 42 middle and 30 right. The replay verifier also checked actual physical racket contacts, the opponent draws and the terminal fault.
* CAD clearance covered 78,102 native steps plus the terminal state. No penetration. The closest pair was the base mounting plate and upper arm, 15.099 mm apart. Replay used 124.8 CPU seconds.
* [Learning audit](verified.json) reconstructed the online decisions and commands in every movement window from public camera and encoder readings. The learner made 86 updates, 85 on successes and one after the final miss. The final posterior is identical to the starting posterior of [carry game 1](carry-01.json.gz). The corrections can change behavior within a single game. The reset controller, initialized identically on game 0, independently reproduced the same actions, windows, credit, events and placements. This is one streak, counted once.

## What changed during play

At tick 5,033, after 52 returns, the fixed and learning controllers encountered the same camera and body history. The projected downward error was 55.011 mm. The [fixed policy](frozen-00.json.gz) corrected at 55 mm. The learner had raised its threshold to 64 mm and skipped that adjustment. Both earned the return and subsequently saw different incoming balls. The fixed game ended at 57. This paired observation proves learning changed a command. The longer game cannot be attributed entirely to that single choice.

The goal also requires a carried learner with a median of at least 30 on at least 24 fresh complete streaks, at most one immediate failure in the first 24, and confirmation on more fresh starts. No fresh roster was used here.

[Controller](../../scripts/experimental/tt754_tolerance_course.py) · [Native verifier](../../scripts/experimental/tt613_witness.py) · [Replay code](../../scripts/experimental/tt462_streak_witness.py) · [Learning audit](../../scripts/experimental/tt754_checkpoint.py)

```bash
python -m scripts.experimental.tt754_checkpoint
```
