# CL842 · Visible flex changed five first drops and gained no consecutive pairs

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/preparation_memory.cjs) · [Simulation and verification](../../scripts/continual/preparation_memory.py) · [Assignments, hashes and scores](results.json) · [Tests](../../tests/test_preparation_memory.py)

**Reject the filter selection rule.** On 83413 second-contact upward speed rose from 33 to 67 mm/s but rise was only 66 mm and the third contact did not qualify. On 83411 the only active hit disappeared. On 83414 the second rise fell from 157 to 130 mm. One edge loss changed to a settled ball. No active pair or through-fourth classification changed relative to the original visual controller.

## Comparison at two seconds

| Controller | Active second | Pairs | Through four | Active / in band | Edge / settled / open | Speed °/s | Jerk per speed s⁻² | Reversals / moving s | After expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CL834 visual | 11 | 9 | 7 | 38 / 12 | 6 / 6 / 6 | 14.84 | 706 | 17.07 | 1.74 |
| Narrow on measured deflection | 12 | 9 | 7 | 38 / 11 | 5 / 7 / 6 | 14.67 | 698 | 16.24 | 1.21 |
| Always use two strongest | 11 | 8 | 6 | 35 / 8 | 6 / 7 / 5 | 14.33 | 680 | 16.21 | 1.21 |

Same 18 releases and six held waits per controller. Two common activation misses, no early starts or changes from prepared references on waits. The apparent advantage over unconditional selection in pairs and through fourth comes solely from avoiding a loss on 83402. Motion uses actual simulated joint readings with unequal durations after expiry. No final flight claim for the new arms. See [CL836](../cl836_crossed_ends/README.md) for full original flights.

## Delivery and learning controls

Use [CL841](../cl841_wrist_rebound/README.md)'s original camera streams, including the ordinary mount movement where present. The evaluator selects the rendered records. The estimator receives only the available ellipse marks and timestamps, encoder readings, nominal lever and earlier tool filters. Check every preparation against its actual issued origin and measured encoder history. At the first play read, deliver the selected pair of response filters only where both relative wrist motion and a better external fit supplied positive evidence. Keep all four on insufficient evidence. There is no later reclassification. Joint response continues learning. The comparison arm always takes the two largest-norm filters, indices zero and two.

Nine preparations selected two filters, six before drops and three before waits. Offer 83410 missed activation. The other five changed commands. 83413 selected zero and three while the other four activated cases selected zero and two. Verify unchanged histories through permission, exact action replay on every fallback, and identical trajectories on identical selected pairs. Preserve all assistance from [CL834](../cl834_crossed_desk/README.md), including known nominal grasp, separate calibration frames, extra acquisition on simulated desk assemblies and empty-space clearance. No physical inference.

Use the CL829 environment and CL841 evidence. Run `python -m scripts.continual.preparation_memory` and `python -m pytest -q tests/test_preparation_memory.py`. About 152.23 Python CPU seconds excluding Node.
