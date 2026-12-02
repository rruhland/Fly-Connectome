# Paid moving-arm returns from independently witnessed extended cells

TT276 uses the actual powered TT273 selected-cell opponent and two unchanged, frozen stock-arm policies. It asks whether the geometrically proven wider arrivals can still yield an ordinary legal return under just the learner's usual stereo RGB and encoders. It does not tune an intervention, give the arm a reference pose from the atlas, or teach it an opponent goal. [Sealed assignment](protocol.json)

The comparison uses eight outcome-blind TT268 measurement assignments across the four intended opening strata, two assignments each. The ordinary and carried banks are TT268's exact before/after six-game TT267 banks. Both get the same measured launches, opening/reply seeds and full natural native endpoint or the longstanding 240-return cap. The historical TT268 records provide an exactly matched roster/seed and bank comparison for the original TT263-only law. When the broadened law changes an actual preceding ball or later stroke, its subsequent opponents are no longer paired shot by shot. The eight recordings are reused from TT268 rather than independent of every historical assessment. [Original-law comparator](../tt268_wing_confirmation/README.md) · [Cell opponent](../tt273_cell_opponent/README.md)

The observer captures every real incoming flight from its legal near bounce through interception or referee expiry. A new exact path must cross the specifically selected three-dimensional lateral, height and depth cell at a certified TT259 patch, with the existing inward ray, disc margin and time support. This is separate from a native contact that censors the planned crossing. An early touch is called same-cell only when both the pre-contact native ball knot and the contact-event ball are in the intended cell. Neither replaces official legality. The report also checks whether a selected cell already occurred in the earlier full TT263 rescans or at a recorded native TT268 contact. Those distinctions prevent treating a changed label or merely sampled blade pose as extended return evidence. [Ordinary bank native tapes](entry.json.gz) · [Carried bank native tapes](carried.json.gz)

| Frozen bank, eight complete points | Original-law own / far | Cell-law own / far | Exact new-cell offers / touched / paid | Fallback offers / paid |
| --- | ---: | ---: | ---: | ---: |
| Before wing practice | 39 / 47 | 38 / 46 | 24 / 23 / 22 | 22 / 16 |
| After wing practice | 41 / 49 | 49 / 57 | 30 / 29 / 28 | 26 / 20 |

The carried bank also paid one earlier native touch that censored the planned crossing. Its total is 49, not 48. Each role earned exact supported cell-flight returns in five distinct games. Of those, 14 entry and 17 carried payments were in cells absent from both the earlier full TT263 timed-flight rescans and the original TT268 recorded contact bins. This corresponds to eight and ten distinct such cells respectively, ten in union. These are samples. Six new-cell arrivals paid both banks on exactly matching far impact and near-bounce events, and the seventh matched new-cell arrival missed in both. The results show successful moving-arm coverage of wider deliveries, **not** that six-game wing practice improved an identical arrival. [Full score vectors, candidate failures, and native examples](results.json)

The first independently verified witness, release 9826 leg 1, reached the same exact new forward cell for both banks at about (−.256, −1.100, 1.170) m. The physical touches were later and deeper at y ≈−1.502 m and −1.459 m. Both strokes scored. More broadly, none of the actual paddle contacts in the panel fell in the nominated 3-D cell on the strict native two-state touch check. The claim is a **legal return of a flight that passed through a novel positively supported cell**, not a strike at that cell or proof of motor control there. Independent full CAD and exact action replay reproduced the five entry and four carried cells in the complete 9826 tapes. There were zero penetrations in 17,958 inspected native substeps, with minimum measured clearance 15.18 mm. [Independent complete native replay](native-witnesses.json)

The entry bank proposed 48 actual portfolios, committing 24 novel and 22 original-fallback strokes. The carried bank proposed 59, committing 31 novel and 26 original-fallback strokes. Two requests in each bank did not commit. The 108 and 139 cell planner invocations include 84 and 108 failed searches respectively. No selected candidate in either panel entered the z≥1.25 m high extension. That is a far-delivery gap under this planner, not a near return failure or lack of static stock reach. To test the upper extension, first qualify higher powered trajectories through a true incoming witness under the same pace and clearance rig; do not infer high-sweep skill from the moderate flights.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt276_active_cells seal
python -m scripts.experimental.tt276_active_cells entry
python -m scripts.experimental.tt276_active_cells carried
python -m scripts.experimental.tt276_active_cells report
python -m scripts.experimental.tt276_active_cells verify
```
