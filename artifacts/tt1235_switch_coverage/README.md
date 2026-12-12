# Which attainable shots did the switching partners deliver?

The switching partners covered **32 of 67** lateral and height cells previously attained by the simulated stock SO101. They missed **13 of 36** supported cells where the arm had already returned an earned reply in wider games. In the two TT1180 incumbent panels, the learner returned **28 of 51** playable earned replies. Eleven of the 23 failures came after a side crossing. Slow crossings accounted for all four no-touch failures on crossings. [Cell counts](summary.json) · [Per-reply witnesses](replies.json.gz)

## Coverage in the arm’s workspace

The two-dimensional grid uses 10 cm lateral and 5 cm height bins with at least two independent attained stock calibration sources. The three-dimensional grid has separate depth bands and requires two independent TT259 routes. A cell receives credit for an actual blade contact or a timed TT273 patch crossing along the recorded flight before contact or termination. [TT272 calibration](../tt272_reachable_coverage/README.md) · [TT273 timed patch rules](../tt273_cell_opponent/README.md)

| Earned replies | Legal / playable | Supported lateral and height cells seen / 67 | Supported cells with depth seen / 83 | Previously returned lateral and height cells absent / 36 |
|---|---:|---:|---:|---:|
| TT957, TT969 prior, TT962 low reference | 214/271 | 48 | 29 | 0 |
| TT1186 scheduled | 58/70 | 28 | 14 | 12 |
| TT1187 switching | 14/26 | 20 | 8 | 21 |
| TT1189 earlier switching | 7/19 | 13 | 0 | 23 |
| TT1203 fresh prior | 14/25 | 18 | 6 | 24 |
| TT1203 fresh added | 13/25 | 16 | 6 | 26 |
| TT1187 and TT1203 fresh prior | 28/51 | 27 | 13 | 17 |
| All switching panels | 48/95 | 32 | 14 | 13 |

All switching panels combined also missed six of the seven atlas cells with depth in which the reference arm made a legal return. Several missing cells were centered and high, 1.20–1.35 m above the floor at y from −1.60 to −1.40 m. Counts describe observed coverage, including arrivals that qualified in more than one cell. Giving each ball at most one cell still allows 32 lateral and height cells and 13 cells with depth across the switching panels. The reference had more replies and different policies. [Wider replay evidence](../tt1015_incoming_coverage/README.md)

### High, low, wide and deep opportunities

A region below counts an arrival once if it touched there or crossed a timed TT273, TT261 or TT256 patch there. The legal return may occur elsewhere on the flight. For example, the single switching ball that reached a qualifying patch at 1.25 m was legally returned after contact at a lower height. A legal return from that patch has yet to appear in these games. These coordinates describe blade opportunities along the observed flight. The receive-line measurements use the fixed plane y = −1.10 m. [Wider replay reconstruction](../tt1015_incoming_coverage/README.md) · [TT1183 switching replay](../tt1183_switch_reach/README.md)

| Region | Reference legal / opportunities | TT1180 incumbent legal / opportunities | All switching legal / opportunities |
|---|---:|---:|---:|
| Height at least 1.25 m | 9/12 | 0/0 | 1/1 |
| Height below .95 m | 3/10 | 0/2 | 0/2 |
| Outer left, x ≤ −.40 m | 5/10 | 0/0 | 0/0 |
| Outer right, x ≥ .40 m | 1/4 | 0/1 | 0/1 |
| Forward, y ≥ −1.20 m | 20/37 | 2/9 | 3/11 |
| Deep, y < −1.60 m | 5/5 | 0/1 | 0/1 |

Five reference balls made legal contact at or above 1.25 m, six did so outside ±.40 m, and five did so behind y = −1.60 m. Those successful contacts give the clearest targets for expanding partner supply. The sample cannot establish how often the far player could have reached the omitted regions from the exact preceding arm strokes. A timed patch starting from ready also cannot establish recovery from the preceding motion. [Stock motion and contact reference](../tt1015_incoming_coverage/witnesses.json.gz)

## Where the learner struggled on delivered balls

The incumbent TT1187 and TT1203 prior panel gives 43 touches in 51 playable replies. That leaves eight no-touch faults and 15 faults after contact. At y = −1.10 m, slow means longitudinal speed below 3.10 m/s, fast means at least 3.90 m/s, and right wing means x ≥ .25 m. Side crossings use the TT1185 ±.12 m cutoffs. [TT1185 change and matching definitions](../tt1185_switch_audit/README.md)

| Incumbent TT1180 subset | Legal / playable | Touches / playable | Distinct launch IDs |
|---|---:|---:|---:|
| Slow side crossing | 3/11 | 7/11 | 10 |
| Fast side crossing | 5/7 | 7/7 | 7 |
| Slow right wing | 5/11 | 6/11 | 11 |
| Fast right wing | 4/6 | 6/6 | 5 |
| Multiple large changes, any pace | 26/41 | 36/41 | 19 |

The comparisons overlap and the pace groups omit intermediate speeds. Within cohorts, the TT1185 match compares the current flight in six dimensions, across different starts and within 0.55 normalized units. Only one of 41 incumbent multiple-change arrivals had a match. The multiple-change ball returned and the matched control failed. In the older wider TT957, TT969 and TT994 sample, both groups returned 50 of 60 matched shots. These comparisons leave the independent effect of the preceding motion unresolved. A test of slow wing reception should pair comparable current flights reached from opposite-side versus same-side prior strokes, with separate scores for no touch, contact without a legal return, and legal return. [Historical matched audit](../tt1185_switch_audit/README.md)

Use the incumbent for that test. Commission paired high, deep and extreme-wing deliveries on the same stock station to test coverage, and check each achieved exposure alongside the score. TT1203 prior had 27 legal arm returns. Its game 4, second point, leg 1 hit the top clamp at the same instant as the near bounce. Excluding this blocked shot leaves **25/27 playable opponent replies**. The ball that hit the camera foot in TT1187 crossed a timed stock patch earlier on the unbroken flight. [TT1203 source](../tt1203_fresh_switch/README.md) · [Reply ledger](replies.json.gz)

Run from the repository root with historical inputs in place.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl \
  .venv/bin/python -m scripts.experimental.tt1235_switch_coverage
```

[Audit code](../../scripts/experimental/tt1235_switch_coverage.py) · [Source hashes and measurements](summary.json)
