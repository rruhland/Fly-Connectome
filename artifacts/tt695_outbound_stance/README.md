# Change how the arm waits for the next physical reply

**Retire this waiting posture.** TT553 returned 29/36 actual follow-up shots. Learning one preparation across four possible replies gave 23, and training on one reply per game gave 27. All 36 incoming fingerprints were distinct under the baseline. The four related futures per game do not count as independent games.

| Waiting rule | Returned / 36 | Gains on 32 exact matches | Losses on 32 exact matches | Median joint distance at reversal | At first TT503 cue |
|---|---:|---:|---:|---:|---:|
| TT553 | 29 | — | — | — | — |
| Four replies | 23 | 2 | 8 | 0.395 rad | 0.070 rad |
| One reply | 27 | 2 | 3 | 0.326 rad | 0.066 rad |

An independent Sol review proposed learning to prepare for a range of different replies to the same outgoing stroke. Use 18 historical TT582 games outside both TT643 panels. On nine training games collect the joint references seven ticks after seeing the ball reverse. The four-reply rule centers the axis-aligned range across the four TT478 responses in each game, then averages those centers across games. The control averages just the first draw per game. This learns one common posture under a joint travel objective. It does not optimize the worst-case legal rate directly.

On nine separate historical games, reissue the same successful current movement for each of four preassigned draws. Once the arm's outgoing ball passes depth −0.60 m in the public camera, approach the waiting posture at bounded rate until the first observed inbound motion. Run TT553 throughout and restore its command immediately upon reversal. Use live cameras and the native physical opponent through the next arm award or failure. An extra unmodified reissue per game reproduced the saved commands and event prefixes exactly. These short interventions cannot measure full rally lengths, and they stop too early to count a further opponent reply reliably.

## Exact comparison and reissue

All outgoing contacts, signed prefixes through contact and legal landings matched the original stock branch. The first exact comparison stopped one worker at game 25. The [audit runner](../../scripts/experimental/tt695_audit.py) finished all missing assigned trials without changing either controller and recorded every difference. For both changed arms, four draws of game 25 differed from stock in incoming fingerprints. The largest absolute numerical difference among corresponding fields of far contact, departure and near bounce across all games was 1.48 × 10⁻¹¹. All cue clocks matched. We retain these four in the totals and exclude them from exact paired gains and losses. They fail the exact-match requirement independently of the performance shortfall.

The recorded branches used 166.3 CPU seconds plus 27.1 seconds of saved shared prefixes, excluding setup and the interrupted attempt.

[Independent signed replay](signed.json) reissued all 16 changed outcomes, including the change on a nonidentical arrival, on a separate court. All 4,833 commands reproduced the event and placement digests with no penetration in 38,632 geometry samples. Terminal geometry checks passed too. Replay took 70.1 CPU seconds.

[Protocol](protocol.json) · [Complete audit](audit.json) · [Live control](../../scripts/experimental/tt695_outbound_stance.py)

```bash
python -m scripts.experimental.tt695_outbound_stance design
for i in 0 1 2 3; do python -m scripts.experimental.tt695_audit "$i" & done
wait
python -m scripts.experimental.tt695_audit report
python -m scripts.experimental.tt695_signed
```
