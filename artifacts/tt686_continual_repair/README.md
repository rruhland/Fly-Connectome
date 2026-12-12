# Chronological correction with protected successes

**Local acquisition and retention passed. Forward transfer failed.** On each previously unseen observation, the direct learner attempted a stroke before seeing the result or lesson. It accumulated the first 116 recorded oblique shots from 17 parent games, practiced another 101 from 17 different parents, then repeated the first group. All grades come from the isolated nominal model on TT678 records. These are development trials.

| Legal returns in rehearsal | TT655 prior | Carry | Reset before B | No protection |
|---|---:|---:|---:|---:|
| First attempts A / 116 | 80 | 82 | 82 | 82 |
| Repeat A after A | 80 | 103 | 103 | 97 |
| First attempts B / 101 | 74 | 74 | 73 | 68 |
| Repeat A after B | 80 | 103 | 84 | 93 |
| New lateral variations of A after A / 232 | 159 | 180 | 180 | 176 |
| Same variations after B | 159 | 181 | 163 | 175 |

On A the protected learner kept the movements of its 82 successes, restored one spoiled earlier success and learned 20 new corrective movements from TT680 following failures. Thirteen were unresolved. It preserved all 103 after B. Unconstrained updates lost ten. On B the carried learner gained two and lost two compared with the prior. The forward gate required three net gains over each control.

At cue +10, a Gaussian kernel maps the six public optical coordinates to a change in the TT655 feedback drive. Each innovation is projected away from every earlier earned input by a recursive block inverse. This preserves the previously issued targets exactly in real arithmetic. A successful action is itself an anchor, even if its correction was zero. At a failure we prefer the unaltered prior if legal, then the acquired TT680 motion if legal. The two fallback labels require training-only rehearsal on the same observation. At execution the only other inputs are current and past public joint readings and references.

Variation probes change sideways speed by ±0.18 m/s while compensating lateral position to preserve projected width. The original posture stays fixed. These synthetic probes do not test transfer between physical rallies. The ordered training passes took 11.9 CPU seconds, with 34.0 more for frozen assessments, in addition to prior TT680 acquisition. No native promotion.

[Protocol](protocol.json) · [Results](summary.json) · [After A](skills-0.npz) · [After B](skills-1.npz) · [Implementation](../../scripts/experimental/tt686_continual_repair.py)

```bash
python -m scripts.experimental.tt686_continual_repair design
python -m scripts.experimental.tt686_continual_repair run
```
