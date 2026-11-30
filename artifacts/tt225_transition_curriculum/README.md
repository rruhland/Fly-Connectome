# Short practice can repeat a movement without teaching the missing receive

**Do not start another short curriculum on this evidence.** A physically feasible change to the practice opponent could make consecutive receives reuse more of the same joint motion, while preserving every continuous placement marginal. In the actual centered archive this would mainly simplify shots that already pay. The missing low center has no demonstrated clean contact neighborhood to progress into. This study consumed no simulator or full-game budget. [Machine-readable archive analysis](screen.json)

## What a different curriculum would change

The candidate was to correlate successive real far placement draws, beginning with smoothly changing shots that demand similar movement and reducing the correlation to ordinary independent full-range shots. A Gaussian copula preserves each requested TT37 marginal and exactly recovers the existing independent law at zero correlation. If admitted, the contrast would be progressive versus interleaved use of identical correlation levels, equal completed receive dose at each level, the same short cap after actual paid returns, and opening draws shared unchanged. Full regulation assessment would remain uncapped, continuously randomized and blind to all practice selections. Because point survival can change the distribution of actual delivered balls, even identical requested marginals would require physical delivery and dose accounting.

This isolates ordering and movement overlap, unlike TT53's recent success-rate sampling, TT73's preview-selected regional difficulty, TT124's virtual contact-size schedule, or TT189's early cap without a transition intervention. No instructor was installed and no side of this proposed comparison was played. [TT53](../tt53_responsive_school/README.md) · [TT73](../tt73_partner_rehearsal/README.md) · [TT124](../tt124_contact_curriculum/README.md) · [TT189](../tt189_short_exposure/README.md)

## What actually overlapped

The screen used the first three genuine legally offered receives from 259 already-played points in three centered courses. It retains all 575 physically completed receives and 336 transitions after an own paid strike. Seventy-one TT189 drills cap after credit, so later missing replies are not labeled failures. No release in these three course samples was repeated across sources. For any learned predictor, the test source and all measured releases from it are excluded from the fit. The comparison remains observational, not a treatment effect.

The requested lateral **change** matched the delivered lateral change closely (r = .982–.989). Requested height changes were less informative (r = .215–.356). In every source, the closer half of requested lateral transitions reduced the mean travel from the prior physical blade contact to the next projected deep ball by more than 20 cm and produced closer pre-contact joint-rate traces. Yet adding transition features to a current-ball model worsened its held miss-probability Brier score in all three tests. That is not evidence of no treatment effect. It is evidence against spending a new course on the assumption that transition strain is the limiting miss mechanism.

| Already-played course | Mean lateral travel, close / wide | Pre-contact joint-rate RMS difference, close / wide | Actual returns, close / wide |
| --- | ---: | ---: | ---: |
| TT189 short practice | 11.5 / 37.1 cm | .401 / .448 | 75/87 / 74/87 |
| TT187 ordinary training | 9.4 / 32.1 cm | .334 / .451 | 40/46 / 41/46 |
| TT200 unfamiliar launches | 8.3 / 31.2 cm | .360 / .436 | 30/35 / 26/35 |

The joint-rate measure compares the issued five-joint movement in the 12 controls preceding contact, averaged over three blocks. It is available only where both had recorded contact and the current stroke met the clean-and-answered definition. It is neither true encoder position equality nor a continuously controlled movement effect.

## The missing contact family is the better first target

Low means projected center of the incoming ball below 1.00 m at a common deep plane. A clean example here is an actual paid stroke, a genuine next legal opponent delivery, no net contact, and a native contact-to-blade-center distance at most 45 mm. That distance is a conservative upper bound on radial distance. Center and wing are assigned from the deep ball projection, not the learned actor's inputs.

| Real receives | Offered | Paid | Clean and answered |
| --- | ---: | ---: | ---: |
| Low center | 29 | 0 | 0 |
| Low wing | 72 | 29 | 2 |
| Ordinary center | 150 | 126 | 49 |
| Ordinary wing | 324 | 315 | 144 |

Only three of the 29 low center arrivals touched the blade at all. Even the three slowest in the under-3.15 m/s band missed contact. At the next center heights (1.000–1.030 m), there are genuine footholds for legal scoring (26 of 45), but not a single clean stroke even in a sensitivity check using 55 mm and counting actual eligible paid strokes whose next reply was censored by the cap. Actual observed clean center contact points begin at 1.033 m above the floor and their median depth is y = −1.589 m.

The conclusion is not an artifact of comparing at a single fixed ball depth. For every missed low, the audit projected the received post-bounce flight to the *individual depth of each* independently observed clean contact. Not one missed low passed within the 45 mm lateral by 24 mm vertical tolerance ellipse. Even the relaxed 55 mm, cap-inclusive analysis produced zero such center support and only two supported wing misses. The median nearest-patch vertical gap across the missed lows was 51.7 mm. This optimistic geometry screen does not even require the blade to align, swing cleanly or move into position on time. Conversely, its simple flight extrapolation and observed patch set do not bound what an untried motion could physically do.

The recommended pivot is a **contact-first curriculum**. Qualify a separate lower or phase-shifted contact family in the original centered workcell on independently varied physical balls, with interior clean placement, a powered answer and normal clearance. Only then arrange earlier and later goals around overlap in that *achieved* contact family. Practice that merely keeps the requested ball closer or gives it more time has no demonstrated bridge to that family. This is a criterion for future experiments, not evidence that a new family already exists.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt225_transition_curriculum screen
python -m pytest -q tests/test_tt225_transition_curriculum.py
```
