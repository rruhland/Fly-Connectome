# CL1517 · A stronger first strike did not pay for a third

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/contact_budget.py) · [Results](results.json) · [Follow-up](FOLLOWUP.md) · [Score and replay](../../scripts/continual/contact_budget_score.py) · [Summary](summary.json) · [Tests](../../tests/test_contact_budget.py)

**Coordination rescued the second strike. Later energy limited the third on those movements.** Across twelve [CL1508](../cl1508_release_learning/README.md) inward releases at .62, a separate search per drop could power every second strike from the original authorized start. Just one movement powered the third across both arm responses and all three spin settings. Changing simulated rebound to .84 at that third collision rescued eight more pairs with the same approaches. This is an assisted diagnostic on known installations. It gives no physical limit, measured material property or learning gain.

## Can the opening supply the missing energy?

Move only the shoulder, elbow and wrist over the archived active window. Keep the actual activation, expiry, pan, roll, rate, acceleration clipping and position envelopes. Unlike [CL1513](../cl1513_paired_lift/README.md), permit any legal pitch position at the last active write, then hold. Use the archived first collision to define the opening interval. Either preserve those writes, force maximum upward pitch requests for that interval or optimize from the first authorized command. Search smooth changes of joint rates over 18 batches of 96 proposals on the original and ±1 rad/s initial x spin. Stress the selected commands with the same three spins and a 20% shift toward the earlier elbow response. Each robust score is the minimum of those six runs. Changing motion can change later visibility and expiry in actual play. Here both were inherited.

| At .62 on every contact | Median opening lift mm/s / rise mm | Nominal third touches | Nominal powered hits / pairs | Robust hits / pairs | Robust second strikes gained / lost vs archive |
|---|---:|---:|---:|---:|---:|
| Archived player | −14 / 73 | 7 | 10 / 0 | 10 / 0 | 0 / 0 |
| Preserve opening, search recovery | −14 / 73 | 7 | 15 / 3 | 11 / 1 | 1 / 1 |
| Force opening lift, search recovery | 14 / 83 | 11 | 6 / 0 | 3 / 0 | 0 / 7 |
| Search from activation | −9 / 78 | 10 | 15 / 3 | 13 / 1 | 2 / 0 |

First impact is free. Score consecutive impacts from the second before expiry, each with lift >50 mm/s and rise ≥45 mm. Third touches include failures of earlier power. No triples here. All first-offer robust scores in order were 1/0/1/1 archived and preserving the opening, 0/0/0/0 forced and 2/1/1/1 free. No scored contacts after expiry. The original movement had only 20–78 ms from permission to impact.

Forced opening met both power criteria on 150201, 150219 and 150221. All three then lost the second powered hit even under nominal conditions. For example, on 150201 the initial rise increased from 71 to 93 mm, but the second fell from 70 to 38 mm. The free search reached 79, 54 and 47 mm on its three contacts. It never powered the first hit on any of the twelve drops.

Both free and preserved openings found pairs on the same three releases at installation zero before the elbow change. Preserving the opening retained only 150202 under stress, free retained only 150201. Each survivor was at least 10 mm inside the edge at both contacts. Neither search passes the four-pair, two-installation screen. A finite search can miss feasible movements.

## Change only the law at an identical third approach

On each tape change the normal restitution coefficient from the third collision onward, including its effect on the friction cap. Reissue all six conditions. Earlier impacts and the incoming third contact matched exactly in lift, radius, time and height. The [post hoc check](FOLLOWUP.md) steps the later coefficient by .01. Entries count robust pairs per twelve offers.

| Same movements, later coefficient | .62 | .64 | .66 | .69 | .72 | .75 | .78 | .84 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived | 0 | 0 | 1 | 1 | 4 | 6 | 6 | 6 |
| Preserve opening, search recovery | 1 | 3 | 3 | 6 | 6 | 6 | 6 | 6 |
| Search from activation | 1 | 3 | 4 | 6 | 6 | 6 | 9 | 9 |

The archive already got seven third touches. Six gained power by .75. The remaining one, 150220, had negative third lift. No increase can clear the positive lift requirement on that approach. Free movements needed less additional energy for six pairs but remained sensitive to the lateral margin. Only five of their nine robust pairs at .84 kept 10 mm of clearance on both contacts. None of the measured pair counts decreased over this grid.

To test sustained motion separately, raise the coefficient to .84 **from contact two**. Keep the original opening. Using the archived continuation gives five robust pairs and no triples. Reoptimizing recovery on that law gives 27 robust hits, seven pairs, six triples, two runs through four and none through eight. Six pairs were centered. Those same new commands reissued on constant .62 give twelve robust singles and no pairs. The advantage depends on the subsequent response as well as coordinating the arm. This artificial change isolates the later rebound. It cannot identify the user's racket or establish a reason to change it.

## Motion cost

Measure all five joints at 30 Hz from activation through the response to the last active write. Speed and jerk per speed are medians in °/s and s⁻². Rapid turns count reversals within three reads. Hold travel is the median over the next 500 ms in degrees. The measurements are simulated.

| Movement | Issued speed / jerk per speed | Issued turns / rapid | Measured speed / jerk per speed | Measured turns / rapid | Hold travel |
|---|---:|---:|---:|---:|---:|
| Archive | 26.75 / 677 | 130 / 37 | 16.43 / 598 | 87 / 18 | .17 |
| Preserve opening | 24.44 / 678 | 137 / 39 | 17.67 / 545 | 107 / 19 | .94 |
| Force opening lift | 22.37 / 908 | 149 / 44 | 14.67 / 665 | 96 / 19 | 1.58 |
| Free | 24.06 / 686 | 151 / 39 | 16.60 / 579 | 118 / 24 | 1.66 |
| Reoptimized for .84 from contact two | 22.50 / 648 | 130 / 18 | 15.95 / 556 | 105 / 15 | 1.09 |

Free movements added 31 measured turns and substantial post-expiry travel. No promotion. If testing a new learned response, distinguish losses at the third contact from missed interceptions and include both height change between collisions and the velocity available after recovery. Preserve the gate and stopping criteria.

## Reproduction and limits

The search sees simulated outcomes and uses future archived timing. No new camera generation, real arm access, policy change, safety claim or qualification. Keep assistance outside the deployed path. The [inputs](../cl1513_paired_lift/prefix.json) and result files include simulator-only fields. The score pass reissues every selected movement, verifies both interventions and checks the original result at .62 and .84. A first development attempt failed the equality check because two temporary source patches overlapped. Applying each independently fixed the error. A regression test covers that case.

From a disposable checkout with generated CL1517 JSON files absent, use one numerical thread and the project Python and C++ environments. Completed search and grading used 39.33 and 31.12 CPU seconds including reaped children, 70.46 total before rounding, excluding the failed development attempt, inspections and tests. Five CL1517 tests passed, thirteen together with CL1510 and CL1513.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m scripts.continual.contact_budget
python -m scripts.continual.contact_budget_score
python -m pytest -q -p no:cacheprovider tests/test_contact_budget.py
```
