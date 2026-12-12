# Physical opening replication

**Stop after 48 starts.** The earlier shared reflex recovered one opening and lost none. We required at least two net gains. The remaining 120 starts were left out as specified.

| Controller | Legal / 48 | On flagged shots / 10 |
|---|---:|---:|
| TT553 archived | 39 | 4 |
| TT708 ordinary drive | 38 | 4 |
| TT716 earlier reflex | 39 | 5 |

Tested the first received ball of each historical TT595 learning game in order. Its original carry policy begins with literal TT553. Replayed the beginning with live camera observations and verified signed command equality up to cue +10. From that posture, issue TT655 feedback commands for ten ticks, then hold until public outcome. When the projected contact lies at least 60 mm off center, test the earlier shared TT716 correction from exactly the same posture. Reissued all ten pairs of flagged command tapes. The alternative learned from TT678 only. It was selected after looking at the earlier nominal studies. We excluded all TT655 source, TT678, TT708 and TT710 games from this pilot by checking assignment intersections.

Native short interventions used 84.1 CPU seconds. They establish the immediate physical score only. The historical starts cannot count as qualification games. We saved 25 public packets per opening through the drive choice.

[Protocol](protocol.json) · [Pilot](pilot.json) · [Implementation](../../scripts/experimental/tt719_opening_reflex.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt719_opening_reflex "$i" & done
wait
python -m scripts.experimental.tt719_opening_reflex pilot
```
