# Test the direction of lower-edge errors in the native court

**Seven real faults rescued and all ten flagged wins preserved, with much less contact-point motion than predicted.** This failed the preregistered mechanical criterion. No gain adaptation was tried. [TT751](../tt751_rim_transfer/README.md) freezes the correction to test the physical explanation on another set of games.

A fresh Sol review identified first contact at least 45 mm below the racket center in 18 of 24 actual [rolling](../tt747_rolling_games/README.md) faults versus 52 of 369 wins. These native coordinates are for retrospective analysis. The controller estimates where the ball will cross the paddle face from the public ball, encoders, current drive and learned TT691 motion and TT395 optical calibration. The signed vertical component of the projected tangential offset at cue +10 flagged 16 faults, including all four immediate failures, and ten wins at −55 mm or below. The threshold came from inspecting these games.

| Identical native approaches | Legal / 26 | Rescued | Spoiled | Opening wins / 4 | Median contact height change |
|---|---:|---:|---:|---:|---:|
| Rolling unchanged | 10 | 0 | 0 | 0 | 0 |
| Aim down | 17 | 7 | 0 | 3 | +1.22 mm |
| Aim up | 10 | 0 | 0 | 0 | −0.93 mm |

Fit the closed-loop response to changes in five joint drives from the TT655 subset of earlier motor interventions. For a flagged shot, map the predicted joint path to paddle center and orientation changes through a local optical Jacobian. Solve a regularized linear inverse for a 25 mm downward translation within the face and unchanged orientation across three samples around expected impact. Scale to at most 0.4 drive change, then apply ordinary encoder feedback and command bounds. This uses one causal movement forecast and an algebraic mapping. It never evaluates multiple shots during play.

Reissue every historical prefix once per point, restoring exact native state for all three branches and checking unchanged commands, contacts and legal landings. Replaying every signed tape reproduced all 78 short trial outcomes and event hashes. Each branch ends at the current award or arm failure. The seven additional awards include three opening repairs, without evidence of how long those altered games would have lasted. On the ten shared wins mean legal landing depth minus absolute horizontal offset shifted from .309 to .306 m. That is measured at the table bounce, unlike TT749's optical placement near the far paddle. Preparation took 2.6 CPU seconds and the branches including prefix and replay took 243.4.

[Protocol](protocol.json) · [Results](summary.json) · [Response](response.npz) · [Implementation](../../scripts/experimental/tt750_signed_height.py)

```bash
m=scripts.experimental.tt750_signed_height
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
