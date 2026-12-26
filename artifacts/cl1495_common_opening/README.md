# CL1495 · Can a single opening cover both possible rebounds?

[Protocol](PROTOCOL.md) · [Prefix replay](../../scripts/continual/common_opening.py) · [Search](../../scripts/continual/common_opening_score.py) · [Independent radius pass](../../scripts/continual/common_opening_audit.py) · [Tests](../../tests/test_common_opening.py)

**Only one of the four first drops with transferred tool knowledge admitted a robust powered recovery in this family.** On those four, changing authorized opening movements moved the first outgoing speed along the shaft by a median range of 24 mm/s. Reversing x spin with the usual opening changed it by 401 mm/s. The first collision usually happens while the requested motion is still propagating through the arm. Do not train a late response on these four releases.

## Trial and counterfactuals

Use the [CL1490](../cl1490_same_handle/README.md) table-initialized drops. Replay both them and the [CL1491](../cl1491_spin_pair/README.md) reversed trials including prior preparation, comparing actuator measurements and collision time, radius, height, rise and speed. The extraction checks physical readings and contacts, with maximum collision discrepancy under 1.1 × 10⁻¹³ in the two histories. The first launch of each installation shares the entire physical state apart from x spin. For the second launch hold the CL1490 physical prefix fixed and vary just the spin at release. Its flipped branch can differ from CL1491 which had a different first experience. Reuse [CL1458](../cl1458_support_hold/README.md) CL1442 online prefixes for wider controls. The launch seeds repeat. No new rendering or controller rollouts.

Try 36 openings by 27 continuations. Before seeing a rebound, retain the original first two pitch moves or request two bounded increments of one common or mixed sign vector. After these writes allow opposing shoulder and wrist offsets of up to 18 counts. After the indicated optical event allow additional pitch offsets of −32, zero or +32 counts per joint relative to the archived proposals. Limit requested step changes to seven before hard clipping and keep both ±34 envelopes, eight counts per exchange, the actual original activation and expiry, pan and roll. Unchanged is also a candidate. The split lies after the actual first collision for every branch.

For each sign require a powered second contact with upward paddle speed above 50 mm/s and rise ≥45 mm. For robustness also hold action constant on that side through −1 and +1 rad/s error. The second number in each cell requires at least 5 mm inside the 76 mm face on every branch. Missing observations count as no new solution. Use the first rising mark and the following side mark for this table.

| Development history | Unchanged both signs | Change only after cue | Same complete action | Common opening then branch | Separate opening by sign |
|---|---:|---:|---:|---:|---:|
| [Transferred tilt](table.json), first four | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 1 |
| Transferred tilt, all eight | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 1 |
| [Livelier](cl1434.json), 32 | 3 / 1 | 7 / 5 | 9 / 4 | 10 / 7 | 10 / 8 |
| [Original](cl1420.json), 32 | 4 / 4 | 5 / 4 | 8 / 6 | 8 / 7 | 8 / 7 |

The robust transferred case was 142028, worst powered clearance 10.22 mm with a common action. A second initial case, 142010, worked at nominal spin with about 1.26 mm clearance and failed the ±1 test. Branching at the first upward sample raised livelier robust counts with 5 mm to eight but left other panels unchanged. Even this privileged split made little difference on the transferred setups.

Identify a rising side mark above .28 m/s after descent below −.28 m/s, then take the next available mark. Both were upward on all 69 eligible offers. Two different exposure times shared a control read on two transferred and five per other panel. 142011 on transfer and 142014 on each other panel had no usable cue. The [audit](audit.json) keeps all 72 original tapes. With only initial x spin removed, unchanged powered 7/8, 31/32, 21/32, including 4/4 on the first transferred attempts. Other spin components remain. The broader [frozen witness challenge](../cl1499_spin_range/README.md) checks this distinction.

The audit measures true radial crossing distance whether or not contact occurred. On the eight transferred releases, median worse-side radius dropped from 92.5 to 83.2 mm under the best shared tape, still outside the face. A pair can also fail on speed or height when both sides touch. On livelier and lower surfaces, median first velocity ranges across openings were 21.5 and 20.6 mm/s vs 427 mm/s from reversing x spin.

The teacher knows outcomes, and the branched teacher can choose separately by spin once a historical mark is available. New actions could change visibility and timing. Future optical inputs, remaining motion and expiry were inherited from the original play. These are finite search results. They cannot prove a physical limit, actual spin distribution or the value of an online learner.

Reproduce from the study environment, one numerical thread, with the generated files absent in a disposable checkout. [Prefixes](prefix.json) and recorded search and audit runs used 133.92 CPU seconds, excluding an exploratory prefix check.

```sh
python -m scripts.continual.common_opening
for panel in table cl1434 cl1420; do python -m scripts.continual.common_opening_score "$panel"; done
python -m scripts.continual.common_opening_audit
python -m pytest -q tests/test_common_opening.py
```
