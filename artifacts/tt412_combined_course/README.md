# One direct policy after central, lateral and wider table-tennis practice

The 20 additional games improved the combined controller's central result relative to the central specialist. On the wider opponent, typical point length stayed at one. Every comparison below uses 16 previously unused measured starts. Each actor finished every scheduled point without coaching or backpropagation. The central and wider laws share the same launch and reply seeds but drive the powered opponent under different placement distributions.

| Incoming law and training | Legal returns / far deliveries | Median arm returns | Games reaching five | Best |
|---|---:|---:|---:|---:|
| Wider TT256, lateral specialist | 21 / 36 | 1 | 0 | 4 |
| Wider TT256, combined practice records | 24 / 39 | 1 | 1 | 5 |
| Wider TT256, combined plus 20 games | 23 / 38 | 1 | 2 | 5 |
| Central, central specialist | 44 / 58 | 2 | 4 | 8 |
| Central, combined plus 20 games | 57 / 72 | 3 | 6 | 10 |

A single model kept the 241 common parent training rows, added 262 distinct central and 592 distinct lateral rows, and then learned from 32 further real coach interventions that earned a legal return and a powered reply during practice. Those added 417 signed joint-correction examples across 12 of the 20 new practice starts. The frozen model issued one joint command per control tick from public optical estimates, encoders and its previous command reference. Evaluation used the same visual phase and depth features as the central and lateral parents.

All 48 wider points independently replayed from their issued commands. The nominal lateral, height, depth and speed ranges came from the stock TT256 positive-reach opponent. The wider trained policy saw incoming shots spanning approximately −25 to +27 cm laterally at the common receive line. Of its 38 delivered shots, 27 crossed a time-matched reachable patch before contact and the other 11 physically touched the paddle. It returned shots in 10 of 67 independently supported lateral-height cells and saw offers in 16. It touched and faulted on 12 shots and entirely missed three. Before the additional 20 practice games, the combined actor had returned shots in 12 cells. These results give no basis for claiming broad consistency.

Release 2966 had an eligible opening feed but no physical opponent delivery in all five roles and remains a zero. The central specialist also lost an eligible far delivery on 14184 after its sixth return. Among the 16 fresh central points, seven lengthened after the combined course, six shortened, and three tied. This is a small central retention test, not proof of uniform improvement through training.

[Full per-game and per-offer outcomes](results.json) · [Central and lateral sources](protocol.json) · [Actual new training motions](practice/practice-credit.json) · [Wider final policy, replay and coverage](stock/trained-coverage.json) · [Complete trained checkpoint](practice/practice-endpoint.npz)
