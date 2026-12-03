# TT426 — condition a direct recurrent swing on an observed departure

TT423 learned one signed action from each incoming camera and encoder history. TT426 asks whether those histories support more useful movement when the model can distinguish a legal outward flight from a low or otherwise nonpaying one. It leaves TT423 running and adds only the learned difference between a specific, previously paid flight and the typical measured departure for the current public approach.

## Learning from measured flights

- The archive contains 216 whole games and 692 physically delivered balls from prior central, wider, and mixed experiments. They include live coached practice and genuinely unassisted direct play. Every original physically finished game and every miss stay in the record. The two new assessment rosters share no raw launch or numeric shot fingerprint with training or prior assignments, and were frozen before fitting. [Protocol](protocol.json) · [Observed flights and rejected measurements](observed-departures.json.gz)
- Use TT416’s forward-transit estimator on the archived public stereo positions. When measured, record ball position at y = −1.05 m and y = −0.65 m and the interval between them. A measured short outward flight can still supply motion labels. An absent crossing has a separate mask and never becomes a made-up low observation. Award/physical contact annotations delimit offline labels only. They are not student inputs.
- There are 498 paid and 103 nonpaying optically described departures with usable approach controls. Both planes were available for 195 paid and 56 nonpaying departures. The remaining 350 usable departures had an incomplete plane pair. Ninety-one nonpaying receipts lacked a suitable observed outgoing-motion label and remain in the ledger. The non-backpropagating ridge fit uses 8,357 actually issued signed rates from 168 distinct releases. [Frozen fit](fit.json) · [Readout and paid goal library](readout.npz)
- Choose a complete goal that an earlier physical ball actually paid, from current camera and encoder context. Nearby nonpaying measured departures reduce empirical support. Recent state memory and current reference generate one signed joint rate. The desired goal is not chosen from hypothetical near-arm rollouts, supplied by the opponent, or inferred from the current ball’s future. Unsupported states and visible recovery retain TT423’s original controller.

## Prospective physical assessment

The unchanged recurrent controller and the sole goal-conditioned variant each play all 16 wider TT256 starts and all 16 harder TT381 mixed starts. Assess complete native points, paid receipts, powered answers and exact same-incoming outcomes. No model selection after held results.

**Do not replace TT423.** The mixed result contains one real new powered opening, but performance regressed on the separate wider panel. The correction did not make many-return points more common.

| 16 fresh points per role | Legal near returns / far deliveries | Powered continuations | Median own returns | Longest |
|---|---:|---:|---:|---:|
| Wider TT423 | 17/32 | 16 | 1 | 4 |
| Wider conditioned | 10/26 | 10 | 1 | 2 |
| Mixed TT423 | 9/23 | 9 | 0 | 2 |
| Mixed conditioned | 11/25 | 11 | 0.5 | 2 |

All 64 points finished by the native referee. The wider controller had four shorter and no longer games. All 16 opening inputs matched exactly and no opening payment changed. On 13972 both arms paid the opening and only the conditioned return drew a powered answer, although it still made one return in the point. The mixed controller had two longer and no shorter games, with both real opening no-feeds preserved. On exact opening 9940, TT423 touched and faulted while the conditioned controller landed legally and received a powered reply. It did not lose a previously paid identical mixed opening. There were no exact same-ball later receipts across either comparison. [Per-point results](results.json) · [Wider TT423](wider-history.json.gz) · [Wider conditioned](wider-learned.json.gz) · [Mixed TT423](mixed-history.json.gz) · [Mixed conditioned](mixed-learned.json.gz)

The add-on changed 418 wider and 459 mixed live joint command clocks. On the eight exact wider openings where both controls had a usable two-plane observation, median distance from the selected x/z at the second plane was 319 mm for TT423 and 323 mm for the conditioned arm, with four closer and four not. Only two mixed openings had that paired optical coverage. The direct model learned different signed commands for different observed departures, but issuing those command differences did not reliably move the observed ball toward the chosen goal. [Held optical comparison](held-optical-compliance.json)
