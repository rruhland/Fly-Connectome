# Fresh online panel after 48 games of timing practice

**Median 17.5 on all 24 preassigned complete streaks. One immediate failure.** The online player reached 30 nine times. Its [148 uninterrupted returns](VERIFIED.md) passed independent command replay and articulated clearance checks. The median misses the required 30, so there is no larger confirmation panel yet.

The [protocol](protocol.json) was sealed before play. The allocator scanned 2,178 files and reserved 24 measured starts plus 16 continuation identifiers with distinct physical fingerprints. Play alternated compact and lateral assignments under the same reactive TT478 opponent. Each fresh start reset the court and retained the primary player's timing memory. The player used the actual camera and body readings and issued all 82,363 commands live. It entered with 1,628 wins and 48 mistakes from TT775 then TT783, and ended with 2,459 wins and 72 mistakes. No planner ran for the arm.

| Policy | Median | Total | Zeros | Compact | Lateral | First 12 | Last 12 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Online with previous experience | 17.5 | 831 | 1 | 47 | 8 | 13.5 | 22.5 | 148 |
| Online from empty timing | 17.5 | 831 | 1 | 47 | 8 | 13.5 | 22.5 | 148 |
| Reset timing per streak | 17.5 | 802 | 1 | 47 | 8 | 13.5 | 22.5 | 148 |
| Freeze previous timing | 17.5 | 831 | 1 | 47 | 8 | 13.5 | 22.5 | 148 |
| TT768 fixed trigger | 18 | 1,003 | 1 | 65.5 | 8 | 13.5 | 23 | 167 |
| TT553 earlier benchmark | 2 | 91 | 4 | 2 | 3 | 3 | 2 | 14 |

In order, the primary scored **5, 0, 148, 6, 41, 3, 29, 12, 120, 15, 83, 2, 65, 3, 26, 19, 35, 15, 83, 16, 46, 1, 48, 10**. The thirteenth start had an undelivered feed and earned nothing for the next serve. On the final start the opponent missed at eight. The next serve added zero and two more legal returns brought the count to ten. All 24 games ended on a real arm fault.

**No acceleration in play.** The carried and empty clocks chose identical movements. Freezing the incoming timing model also matched them. In the only changed game versus reset, both made the first changed shot and the eventual scores were 83 and 54. The fixed trigger changed five games, each first differing award was legal for both policies. Its total advantage therefore comes from different subsequent trajectories. Later games have different assignments. The improvement between halves alone cannot establish learning. See [timing ablations](../tt790_memory_audit/README.md) and [revisiting earlier rosters](../tt791_revisit/README.md).

## Exposure and reliability

TT478 physically replied to **830/831** legal returns (99.88%). A 20,000-draw whole-streak percentile bootstrap gave 99.52–100%. Treat this as a description of uncertainty on a small and uneven panel. Only one reply was missed. The independent sample size for rare events is small.

The 855 offers had 855 distinct measured position and speed triples at y = −1.10 m, with 229 left, 400 middle and 226 right lane labels. Horizontal coordinates ranged from −0.327 to +0.310 m, heights from 0.792 to 1.095 m and speeds from 2.64 to 5.05 m/s. Only five crossed outside ±0.30 m there. The long compact rallies contribute 741 offers against 114 lateral. This shows continuous variation but leaves coverage of the full reachable envelope unverified. Coverage is measured after play and never enters the actor.

All nine 30+ games came from the compact assignments. The lateral games included 112 contacts on 114 offers, five long faults, four floor faults, two outs and one own-half failure. Compact had eight own-half faults, two floor faults, one out and one ball hitting the clamp. These patterns motivate testing the two assignments separately.

## Cost and checks

The primary used 1,020 CPU seconds including command checks for 1,372 simulated seconds. The point logs attribute 61 CPU seconds to command generation, about 0.74 ms per control on average. The other five arms used 683 CPU seconds combined. All TT553 games ran live. Other controls can reuse a game only after reproducing every active joint command and slow choice. Disagreements run live from the assigned start. For each role, read its own trace for clock updates and use `resolve(role,i)` for its physical record.

[Audit and complete scores](summary.json) · [Runner](../../scripts/experimental/tt786_fresh_clock.py) · [Audit code](../../scripts/experimental/tt786_audit.py). With the environment in HANDOFF, run `python -m scripts.experimental.tt786_fresh_clock carry`, then repeat with cold, reset, locked, gated and stock. The follow wrapper optionally schedules controls after the corresponding live record. Existing games resume by hash. Run `python -m scripts.experimental.tt786_audit` to recompute all role histories, stream identity, prior-to-update predictions and awards. All uses after this audit are historical development.
