# Transferring the rising stroke to wrist-camera openings

**Earlier rapid practice recovered two of the three openings that failed with both camera setups.** That result allowed 24 teacher trials. The first direct movement recovered one shared failure with wrist-only vision and two with hybrid vision. The rules for choosing that stroke also displaced previous wins. Leave TT937 unchanged.

## What the teacher could change

[TT2330](protocol.json) reused the eight [TT2256 and TT2258 openings](../tt2250_wrist_table/README.md), individually with the original pregame memory, TT1348 stance and corrected TT1057 attachment. The hybrid condition has a wrist camera and one external camera. We reconstructed public commands up to the TT937 decision to begin a stroke in each setup, confirming the original award and paddle separation velocity when present. The two teachers in a given setup start from the exact same physical state. Different sensor histories can cause different starting ticks and postures across setups.

The first teacher tried the six unmodified [TT2312 movements](../tt2310_rapid_practice/README.md), then three rounds of six variations around the best two movements so far using the TT1550 teacher grade. It uses the public optical packet at onset to initialize the motion. The second teacher started with the entire recorded control sequence and varied five joint commands smoothly around ticks four and twelve. That sequence contains later responses to camera images and is for diagnosis only.

The [first capture design](initial-design.json) stopped before saving a pair. Its check for the original score counted an opening feed as a legal arm reply. Its assembly check also recomputed clearance after the arm moved. The current test checks clearance once at the original posture and requires a legal opponent delivery before any arm credit. No earlier scores were used.

### First successful teacher attempt out of 24

A dash means all attempts failed. Columns show the two views separately. The last two columns give results for variations around the archived controls.

| Launch | Original wrist / hybrid | Earlier movements wrist | Earlier movements hybrid | Recorded wrist | Recorded hybrid |
|---|---|---:|---:|---:|---:|
| 9350 | Loss / loss | 13 | 1 | — | — |
| 3688 | Loss / loss | — | — | — | — |
| 4722 | Win / win | — | 1 | 1 | 1 |
| 7912 | Win / win | 13 | 13 | 1 | 1 |
| 7694 | Win / win | 13 | — | 1 | 1 |
| 6739 | Loss / win | — | — | 7 | 1 |
| 4312 | Win / loss | 14 | 7 | 1 | 7 |
| 10687 | Loss / loss | 1 | 1 | 14 | 19 |

[TT2331](summary.json) replayed every selected winning sequence to a legal bounce in full native simulation, 22 awards across 2,952 commands. Maximum absolute departure velocity component discrepancy was below 2×10⁻¹³ m/s. The selected stroke may differ from the first successful one. Of the shared failures, the selected earlier-movement recovery on 9350 survived both ±1 mm incoming height changes at onset in each view. The recovery on 10687 did not. Neither teacher recovered 3688. Its wrist-only onset was tick 55 versus 61 for hybrid. At wrist onset the estimated longitudinal ball position was −0.49 m versus −0.10 m in the evaluator, and forward velocity was −6.73 versus −4.28 m/s. Hybrid was close on both measures at tick 61 and still failed. The two views show distinct estimation and movement limitations.

## What transferred on the first attempt?

[TT2332](../tt2332_wrist_choice/summary.json) applied existing rules to the same historical inputs after inspecting first-attempt outcomes. The TT2054 selector previously compared TT2051 against TT994 in rallies. Here its alternative is the original TT937 opening. The low rule uses the TT2270 projected crossing height at or below 1.04 m. No teacher, action search or simulator input is needed to generate the direct joint sequence.

[TT2333](../tt2332_wrist_choice/verified.json) reissued all 16 direct rises in 2,204 native commands. Each used the unchanged recorded prefix, measured joints and original camera packet at the intervention. There were no new images or further corrections after commitment. Each comparator either kept the original result or used that verified intervention. These are single-shot counterfactuals. TT2259 found a numerical mismatch in pre-intervention ball events for 7694. It remains in both single-view tallies and is excluded from the matched comparison.

| Choice | Wrist all 8 | Hybrid all 8 | Wrist matched 7 | Hybrid matched 7 |
|---|---:|---:|---:|---:|
| Original | 4 | 4 | 3 | 3 |
| Always TT2051 | 1 | 3 | 1 | 3 |
| Frozen TT2054 | 2 | 3 | 1 | 2 |
| Frozen TT2283 | 3 | 3 | 2 | 2 |
| Low projection | 4 | 5 | 3 | 5 |

Low projection saved 10687 and lost 4312 with wrist-only sensing. With hybrid sensing it saved 9350 and 10687 and lost 7694. No rule saved an opening without displacing any wins across both views. These data neither establish improvement on fresh starts nor verify performance on hardware.

## Reproduction

Run python -m pytest -q tests/test_tt2330_wrist_opening.py in the project virtual environment with PYTHONPATH=.:src, MUJOCO_GL=egl and OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and LP_NUM_THREADS set to 1. To regenerate in clean output folders, invoke python -m scripts.experimental followed by a dot and the module name. Keep each invocation in a separate process.

1. tt2330_wrist_opening design followed by run SLOT for slots 0, 1 and 2.
2. tt2331_wrist_witness SLOT for the same three slots, then report.
3. tt2332_wrist_choice without arguments.
4. tt2333_direct_witness SLOT for the same three slots, then report.
