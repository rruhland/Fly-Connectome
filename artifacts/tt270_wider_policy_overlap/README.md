# TT270 · Do intact learned players cover different wider misses?

Compare the two full frozen TT260 learners on the **same 12 measured starts and entire opponent streams** previously used for TT264. The primary comparator is the archived TT264 entry policy, with its carried policy kept as a secondary reference. TT270 does not train new policies, mask either learned lookup, touch its body fixture, or prescribe a live ball at the simulator boundary.

Neither TT260 policy trained on any of the twelve exact measured release fingerprints. The check follows nine linked motor acquisition stages and excludes the initial motor banks, known teacher rosters and associated regulation trials. The panels and opponent calibration were already observed by the research project. This is a paired overlap screen, not a globally unseen wider benchmark or an assessment of new learning.

The fixed TT263 law may choose another sampled target if its first sector is not physically feasible, but commits before impact. It is not unrestricted full-table play. Every real natural result stays in the whole-game denominators. Native flight replay records realized timing-supported sectors and reports contact before any established patch separately. Opponent requests or selected aims cannot substitute for an observed incoming trajectory.

An exact common offer requires the same measured release, delivery ordinal, full physical far contact, actual legal near bounce, and receive-line record. An answer on an unmatched later ball is not an exact rescue. A useful complementary result would require different exclusive rescuers on opposite actual wings, on separate releases, with real subsequent replies. A union of successful policies on exact shared balls is an upper bound, not the observed performance of a routing policy. [Sealed comparison and acceptance rule](protocol.json)

## Result · No complementary policy switch

The two TT260 policies did not fill each other's gaps beyond TT264 entry. Age 216 repaired two native-identical failures of age zero, but **TT264 entry and carried already answered both**, and age zero supplied no unique return. The exact common-shot union was the same **13/14** already earned by entry and age 216 separately.

| Frozen policy | Arm / far returns | Median arm returns | Zeros | At least five | At least fifteen |
| --- | ---: | ---: | ---: | ---: | ---: |
| TT264 entry, archived primary reference | 57 / 69 | 4.5 | 1 | 6/12 | 0/12 |
| TT264 carried, archived secondary reference | 53 / 65 | 3 | 1 | 5/12 | 0/12 |
| TT260 age 0 | 37 / 49 | 2.5 | 2 | 4/12 | 0/12 |
| TT260 age 216 | 51 / 63 | 3 | 1 | 4/12 | 1/12 |

All 24 new full assignments completed and independent native action replays reproduced every score, event and placement. The opponent legally delivered on all 112 actual eligible feeds. It exposed 41 versus 48 independently witnessed timing-sector paths and eight versus fifteen actual early-contact cases in the age-zero and age-216 arms. The original control loops used 129 and 168 CPU seconds. The headless native audits used 36 and 47 more. [Age-zero tape](age0.json.gz) · [Age-216 tape](age216.json.gz) · [Age-zero realized paths](age0-native.json.gz) · [Age-216 realized paths](age216-native.json.gz)

Twelve actual opening balls matched exactly across all four policies, and two later receipts also matched all four. Of the 14, eleven paid for all four, one failed for all four, and two paid for everyone except age zero.

| Same actual receive | TT264 entry | TT264 carried | Age zero | Age 216 |
| --- | --- | --- | --- | --- |
| 11023 opening, right | Paid and answered | Paid and answered | Touched, no legal return | Paid and answered |
| 11457 second offer, high | Paid and answered | Paid and answered | No touch | Paid and answered |
| 15541 opening, left | Miss | Miss | Miss | Miss |

On the exact right arrival, all four achieved contact. Age zero's outgoing ball moved 3.90 m/s laterally, 0.095 m/s **toward the learner** and .93 m/s downward. Entry and age 216 instead launched at 2.06 and 2.40 m/s toward the far side, with over 5 m/s upward. This is a real same-receive stroke difference and not just a longer trajectory. The high ball's difference was interception, and the left remained a common miss. No pairwise comparison contained a new opposing-wing conversion beyond this known right loss, and the three-way complement screen returned empty. [Exact received signatures and actual sectors](results.json)

The wider-depth return totals improved by 14 from age zero to age 216, with paired mean +1.17 and release-bootstrap interval −1.00 to +3.58. Against entry the corresponding means were −1.67 (−4.00 to +.33) and −.50 (−2.58 to +1.67). The age-216 model shared 15 exact offers with entry and never differed on any of them. Their binary outcome correlation is exactly 1.00 on those 15 offers, but this is just fourteen joint pays and a joint miss. The per-release whole-game rank correlations were .25 for entry/age0, .83 for entry/age216, and .26 between ages. These are descriptive on twelve assignments and do not substitute for exact incoming comparisons.

| Actual timing-confirmed region | TT264 entry paid / offered | TT264 carried | Age zero | Age 216 |
| --- | ---: | ---: | ---: | ---: |
| Left | 9/13 | 6/9 | 3/7 | 7/10 |
| Right | 1/7 | 1/2 | 1/4 | 2/6 |
| Earlier touch, sector not confirmed | 14/15 | 12/15 | 8/8 | 12/15 |

These conditional denominators differ after policies change subsequent physical flights. The result does not show that all future misses will coincide. It does show that the available apples-to-apples returns do not support a policy router. If learning continues, keep the successful reference behavior and target the exact late wing failures separately. For 11023-like contacts, learn the direction and elevation of the **actual outgoing ball**, not simply whether the arm touched. For the verified common left miss, diagnose gain and timing from its own camera and encoder observations before committing to a new early movement.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age0
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age216
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age0-native
nice -n 8 python -m scripts.experimental.tt270_wider_policy_overlap age216-native
python -m scripts.experimental.tt270_wider_policy_overlap report
python -m pytest -q tests/test_tt270_wider_policy_overlap.py
```
