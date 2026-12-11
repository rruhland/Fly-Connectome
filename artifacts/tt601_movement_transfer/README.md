# TT601 · Transfer of fixed movements to nearby later balls

One fixed movement repaired a new, physically nearby ball. On compact receive 4558, the left variation bounced 3.5 cm from the original with a 0.16 m/s change in bounce velocity. TT553 faulted. The archived correction returned the ball legally, TT478 answered, and TT553 paid the next ball. The same correction preserved both returns on the right variation. The issued correction stayed between .086 and .087 RMS on all three balls.

| Later donor family | Original TT553 → field | Left TT478 request | Right TT478 request |
|---|---|---|---|
| 4558 compact, receive 2 | Fault → paid, next paid | **Fault → paid, next paid** | Both paid current and next |
| 4087 compact, receive 5 | Fault → paid, next paid | 10.5 cm and 1.62 m/s away | 10.1 cm and 1.35 m/s away |
| 3873 lateral, receive 2 | Fault → paid, next paid | 17.1 cm away | 16.5 cm away |
| 5984 lateral, receive 3 | Fault → paid, next fault | TT478 made no contact | Both paid current. Next fault → paid |

The 5984 right variation was 3.3 cm and 0.17 m/s from the original. The changed legal stroke produced a different opponent reply. The stock and corrected branches shared the same measured incoming ball for the stroke under test. The continuation compared the two actual next balls produced by that stroke. [Signed local repair](00-left.json.gz) · [Signed continuation change](03-right.json.gz)

Both compact donor fields preserved the original paid ball on control 12719. The 4087 correction turned the following TT553 return into a fault, although the current ball remained legal. Its assigned control variation was 37.8 cm away. Both lateral fields kept the current and next TT553 awards on control 11487 and its 9.5 cm variation. In total, the six actuated comparisons on the dedicated paid roots preserved all six current awards, with one following award lost. [Compact control](04-center.json.gz) · [Lateral control](05-center.json.gz) · [Lateral variation](05-right.json.gz)

## Physical checks

Six original TT553 suffixes reproduced the exact signed commands, native event prefixes and current/next outcomes. All four corrections reproduced their archived donor controls and outcomes through the scored horizon. TT590 originally continued past that horizon, so its replay was checked against the matching prefix of the longer archive. The isolated corrections stopped before the next far contact in all 13 actuated trials, leaving the actual next receive to TT553. The 5984 movement uses the same frozen joint-space intent and recalculates its original projection from the live cue. The other three use fixed two-phase coefficient vectors. All corrections consume current optical and body measurements and use the original actuator limits. [Protocol](protocol.json) · [All assigned results](results.json)

The ten new assignments changed only the targeted TT478 request after the same earned prior stroke. They aimed for a 3.5 cm lateral shift in request space. Four realized materially different balls within the registered .12 m and 1.25 m/s locality limits. Five exceeded a locality limit and one produced no far contact. Every assignment remains in the ledger. Only one qualifying local variation exposed a current miss by TT553. The observed repair establishes transfer for a specific later movement, while the realized coverage is too small to estimate how often this occurs across donor families. [Missing far contact](03-left.json.gz) · [All assignments and actual perturbations](results.json)

The initial commissioning rejected numerically identical native event prefixes because the live vectors were tuples and the archived vectors were lists. After correcting the comparison to use canonical digests, the cases, requests and motor fields were verified identical to their original assignments. The retained commissioning evidence contains the initial receipts, including the non-contact. Both passes used 173.71 process CPU seconds on cores 0 and 1, of which 72.48 were commissioning. [Commissioning](preflight/protocol.json) · [Core 0](clock-0.json) · [Core 1](clock-1.json)
