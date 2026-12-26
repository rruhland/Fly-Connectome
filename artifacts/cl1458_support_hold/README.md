# CL1458 · Can a strike finish after table-camera support ends?

[Protocol](PROTOCOL.md) · [Physical reconstruction](../../scripts/continual/support_prefix.py) · [Independent branches](../../scripts/continual/support_hold.py) · [Results and source hashes](results.json) · [Tests](../../tests/test_support_hold.py)

**Yes, but the late sequence remains vulnerable.** On the livelier surfaces, all seven online three-hit runs survived holding the last target at the first unsupported read of the simulator. Requiring the observed support windows from eight old Desk sessions retained only 17 of 56 triple comparisons. The [earlier timing check](../cl1443_desk_window/README.md) found ordinary support through the original fourth contact in only two. A committed movement can finish after camera support disappears. Nothing here permits continued writes.

## What was interrupted

Use the latest delivered table point with age strictly below 70 ms. A newer blank clears it. At the first unsupported active read hold the preceding target on **all five axes** through the original horizon. Keep the exact motion through that read, delayed mechanical response, release protections and original expiry. No wrist fallback or reacquisition. Compare each [CL1442](../cl1442_renew_motion/README.md) history with its own uninterrupted replay. Each panel and profile has 32 releases and four inactive waits across four setups. The same seeds recur. Score consecutive hits starting at encounter two with speed >50 mm/s and rise ≥45 mm.

For Desk stress, align by active read index to each public Desk 65 R8 window 51–58. The completion control also stops at the first missing recorded read. The table condition additionally requires ordinary support at each recorded read. Preserve simulated timing. The measured windows include delivery delays, optical blanks and two terminal discontinuities. They depend on different trajectories. These 256 crossings per row represent eight repeated stresses on 32 simulated drops.

Cells give powered hits / runs reaching at least three. The first two columns count 32 releases. The last three count the 256 crossings.

| Surface and profile | Unedited | Native hold | Repeated baseline | Require completion | Also require table |
|---|---:|---:|---:|---:|---:|
| Livelier online | 41/7 | 41/7 | 328/56 | 301/32 | 286/17 |
| Livelier frozen | 39/7 | 39/7 | 312/56 | 279/31 | 262/19 |
| Original online | 25/1 | 24/1 | 200/8 | 190/6 | 187/3 |
| Original frozen | 20/0 | 19/0 | 160/0 | 152/0 | 152/0 |

- **Native loss.** On both original profiles the only loss was 142013. The online hold began three reads after activation. At contact two, speed fell from 201 to 10 mm/s and rise from 79 to 49 mm. Three more exchanges, including two unsupported ones, sufficed in hindsight. No native triple was lost. No interruption condition gained over unedited play.
- **Late motion.** In the last column, 15 of the 17 livelier online fourth contacts occurred after the hold began. Frozen retained 19 triples, 17 completed after the hold. Its only four-hit run survived all native commands but none of the eight combined Desk stresses. Original online retained three triples, all before interruption.
- **Profiles.** All first offers matched, including their prefix scores. First-offer totals across the eight Desk windows fell from 56 to 50 on livelier and stayed 24 on original. Against frozen, online gained 38 and displaced 14 powered hits on livelier under the combined stress. On original it gained 43 and displaced eight. The livelier net +24 came from rooms three and four (+8 and +16). This tests retained histories. No learner received the changed trajectories or their outcomes between offers.

## What could a wrist camera rescue?

For each lost comparison, count how many additional consecutive simulated readouts would first restore the original score in hindsight. Do not cross original expiry or a missing completed Desk read. Then require every unsupported exchange along that prefix to have a gap under 170 ms from the last good point of each failing stream and a simulated wrist ball mark younger than 68 ms. This uses the latest positive wrist detection even if a newer wrist image is blank. A mark is only a necessary condition in this optimistic screen. No test of trajectory identity, verified crossing or eligible reacquisition is implied. No wrist signal was used to issue the intervention.

On livelier online play, only 15 of the 42 lost crossings had a restoring prefix by that deadline. They needed 1–4 more exchanges. All 15 passed the gap check and 13 had fresh simulated wrist marks throughout. The 27 remaining losses could not be recovered by continuing the original commands inside the completed window. On original online play, 11 of 13 had enough time, nine with wrist marks. Eight of these nine were repeats of the same loss on 142013.

**A longer prefix can hurt.** On livelier online seed 142031, holding after 17–19 active exchanges gave three hits. After 20–24 it gave two. From 25 it returned to three. Seed 142022 retained three hits on all eight windows. This argues for preserving actual delayed response and evaluating interruptions in closed feedback. It does not identify a safe stopping time.

## Reproduction

The expanded CPU allocation allowed both frozen panels. The [capture](../../scripts/continual/support_prefix.py) replayed native measured trajectories and encounters. An independent sliding-contact solver matched 1,052 encounters on 384 unedited and perturbed checks within 2.30 × 10⁻¹³. The 3,264 command prefixes include each full trace and every earlier hold. Both 34-count position bounds and the eight-count step bound hold throughout.

Run `.venv/bin/python -m scripts.continual.support_hold` and `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_support_hold.py` from repository root with the CL1443 public Git object. The sixteen saved prefix files include offline grading state. For independent extraction, start in a scratch copy without those files and run `.venv/bin/python -m scripts.continual.support_prefix vision`, then repeat with `frozen`. Keep the simulation import environment used for CL1442. Prefix generation used 89.97 and 101.48 CPU seconds, final scoring 4.04 s and byte-identical verification 3.79 s. Six tests passed.

In [results](results.json), `scores[j]` keeps the first j active command targets and holds the last allowed position thereafter. Index zero keeps the prepared position. Contact vectors give upward speed, rise, radial offset, time and height in SI units. A missing encounter is all zeros. The suffix is scored through the original simulated horizon even when evidence ends early. This cannot establish restoration, the next activation, device readiness or safety.
