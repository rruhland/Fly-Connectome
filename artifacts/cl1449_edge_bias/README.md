# CL1449 · How much registration error can a 76 mm alert tolerate?

[Protocol](PROTOCOL.md) · [Offline analysis](../../scripts/continual/edge_bias.py) · [Pinned results](results.json) · [Tests](../../tests/test_edge_bias.py)

**Keep the camera alert as an observation. It cannot certify departure.** The [CL1447](../cl1447_departure_turns/README.md) alert never preceded another contact in these unaltered histories, including 96 earlier offers with disjoint seeds. A +10 mm bias or 10% larger displacement scale put the alert before seven more powered hits across four CL1442 runs. No actions changed. The number of hits an intervention would displace remains unknown.

## What the controller sees

Every one of 9,233 nonempty samples, including waiting frames, matched [independent reconstruction](../../scripts/continual/ready_feedback.py) exactly. [Vision](../../scripts/continual/flexible_desk.py) establishes a lock across five consecutive qualifying observations with the wrist visible. It uses the median stationary face center and median held ball radius. The reported y in millimetres is **20 × (ball image x − locked face image x) / held ball radius in pixels**. It is public, one-dimensional and relative to the stationary reference. The [physical grade](../../scripts/continual/drop_start_score.py) uses both components in the moving face plane. Translation of both image coordinates by the same amount cancels. Motion of the face after locking, perspective and errors in the held scale can change the interpretation.

The apparent face translation in these units had a median absolute magnitude of 2.45–3.04 mm and a 95th percentile of 9.25–13.44 mm across CL1442 groups. All 2,819 active sample points had a corresponding face observation. These magnitudes give context for the stresses. They do not measure actual persistent camera bias. Using the observed moving face directly reduced alerts on CL1442 without flagging a later contact.

## Falsification on fixed trajectories

Take the first active nonstopped read with a delivered |y| strictly over 76 mm. Grade contacts strictly later than the read. “Prefix” counts runs with powered hits ahead in the consecutive sequence from contact two (speed >50 mm/s, rise ≥45 mm). “Hits” counts those future powered contacts. Bias or gain affects only the alert. Each cell lists **alerts / later physical contact / prefix / hits**.

| Observer | CL1442, 128 offers | Earlier, 96 offers |
|---|---:|---:|
| Locked center | 87 / 0 / 0 / 0 | 34 / 0 / 0 / 0 |
| −5 mm | 85 / 3 / 0 / 0 | 34 / 1 / 0 / 0 |
| +5 mm | 84 / 1 / 1 / 1 | 36 / 0 / 0 / 0 |
| −10 mm | 81 / 3 / 0 / 0 | 33 / 3 / 0 / 0 |
| +10 mm | 84 / 4 / 4 / 7 | 38 / 0 / 0 / 0 |
| ×0.90 | 66 / 0 / 0 / 0 | 27 / 0 / 0 / 0 |
| ×1.10 | 94 / 7 / 4 / 7 | 44 / 2 / 0 / 0 |
| Moving center | 81 / 0 / 0 / 0 | 36 / 0 / 0 / 0 |

- [CL1442](../cl1442_renew_motion/PROTOCOL.md) reuses 32 seeds on two surfaces with updating and frozen response. All releases activated. Forty-one runs had no nominal alert. Livelier vision and frozen had 27 and 26 nominal alerts. Original vision and frozen had 17 each.
- [CL1412](../cl1412_steady_grip/README.md) repeat and fresh plus [CL1414](../cl1414_fixed_handle/README.md) vision gave 9, 11 and 14 nominal alerts respectively. Of 96 offers, 62 had no alert, including one missed activation per group. All 28 waits across both comparisons stayed inactive.
- The smallest nominal margin before any physical contact was 2.55 mm on livelier 142010. Before a powered contact the minimum was 3.63 mm on original frozen 142029. A +5 mm bias alerted just 15 ms before that hit. A changed command might have little time to matter there.
- Under +10 mm the livelier vision triples 142031 and 142033 had **205 and 298 ms** to the next contact. Original vision 142033 had 143 ms. Each still had two powered hits ahead. Original frozen 142029 had 82 ms and one. The ×1.10 screen exposed the same four runs. These repeat observations do not estimate a real failure rate.

## Public Desk 65 observations

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) preserves only the displacement from the current face in held radii. On these R8 histories |dx_r| > 3.8 fired in six of eight sessions, identically with and without requiring a reconstructed point. It occurred after the [second visible low](../../scripts/continual/desk_landmarks.py) five times. On 52 its first crossing at 4.034 radii arrived on the same read as that low at +400 ms. Attempts 55 and 57 never crossed. Lows require later confirmation and cannot establish contact. These extracts lack the raw stationary coordinate for a direct test.

Retain existing controls and safeguards. A future simulation comparison should perturb registration within a run, render the altered motion and count both displaced hits and actual settling. No physical permission or inferred stop follows from a camera threshold.

Run `.venv/bin/python -m scripts.continual.edge_bias` then `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_edge_bias.py` from the repository root with the public Git object available. Standard library, no random draws, 1.913 CPU seconds for replay. Five tests passed. Saved alert time is ms from the simulated release clock. Desk time is ms since activation. Source hashes cover the original recordings and analysis files.
