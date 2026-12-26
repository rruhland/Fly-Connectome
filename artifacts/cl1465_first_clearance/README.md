# CL1465 · How much earlier could the same cameras indicate a drop?

[Protocol and follow-up](PROTOCOL.md) · [Timing replay](../../scripts/continual/first_clearance.py) · [Results](results.json) · [Tests](../../tests/test_first_clearance.py)

**Keep the existing release checks and timing.** On eight [Desk 65 activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), even optimistic use of the same side image recovered only 6.46 ms at the median. One previous image showed appreciable descent. That attempt still lacked time for a 1 mm lift. In simulation, earlier processing of identical evidence would also expedite four hidden-hand mistakes and 24 mistaken substitutions.

## How much could a real opening move?

Use the [CL1432](../cl1432_opening_phase/README.md) low at its frame stamp less the assumed exposure age. Compare each low with that recording's first encoder-derived lift of at least 1 mm sustained to the next read. The first read marks onset retrospectively. The next read confirms it. Positive margin means the onset preceded the estimated low.

| Assumed image age | Median lead from activation | Five-joint onset before low | Median margin | Confirmed before low | Onset with earlier image processing | Three-axis onset before low |
|---|---:|---:|---:|---:|---:|---:|
| 20 ms | 93.9 ms | 5/8 | +27.2 ms | 2/8 | 7/8 | 3/8 |
| 40 ms | 73.9 ms | 5/8 | +7.2 ms | 1/8 | 5/8 | 3/8 |
| 60 ms | 53.9 ms | 2/8 | −12.8 ms | 0/8 | 2/8 | 2/8 |

The five-joint column uses the archived kinematic heights. CL1432 projects the three rounded pitch readings onto the Ready tangent. Near 67 ms, records 51 and 52 reach 1.01 mm by the first method and .97 mm by the second. This changes the detected onset by a full read. At 40 ms age, the three-axis median paired margin was −25.54 ms. At 2 mm the full model's count falls to 1/8. Interpolating the five-joint height at the estimated low gives a median 2.21 mm. None of these estimates measures actual blade flex, contact time or energy added.

The activation frame reached the host 10.68–17.08 ms before the control read. Using [CL857's fitted side allowance](../cl857_host_delivery/README.md) of 4.81 ms leaves 5.87–12.27 ms to recover. Using nine ms leaves median 2.27 ms. The optimistic comparison shifts the same response earlier by that amount. It assumes immediate scheduling and an available wrist. First verified writes completed a further median 10.46 ms after activation. This time is already in the recorded onset. No wrist timestamps, support pixels, untriggered attempts or actual exposure ages are available in these extracts.

## Could the controller know a batch is complete?

[CL774](../cl774_first_authority/README.md) considered the last receipt used by an eventual decision. That time is clear in hindsight. To get a causal comparison, check each delivery in the simulated acquisition model. When both streams have delivered recently enough that even the fastest next image cannot enter this 30 Hz read, the batch is complete. Preserve the original freshness deadline, inputs and all final guard decisions. Require 32 ms minimum spacing per stream with fixed 4.81 ms side and 1 ms wrist delivery costs. Confirm the closure time against all 3,393 batches with independent wrist queues in CL1421 and CL1423. CL1420 and CL872 have only the paired wrist marks. Physical cameras need independent validation of the spacing assumption.

| Development drops | Accepted | Before first contact | Median lead | Median saved | At least 67 ms | At least two 30 Hz periods |
|---|---:|---:|---:|---:|---:|---:|
| [CL1420](../cl1420_as_placed/README.md) recorded read | 32/32 | 32 | 40.8 ms | 0 | 5 | 6 |
| Check once halfway | 32/32 | 32 | 45.0 ms | 0 | 6 | 7 |
| Close on delivery | 32/32 | 32 | 54.5 ms | 10.0 ms | 9 | 9 |
| Last receipt in hindsight | 32/32 | 32 | 57.0 ms | 12.7 ms | 9 | 9 |
| [CL1421](../cl1421_sparse_camera/README.md) slower read | 29/32 | 27 | 43.3 ms | 0 | 6 | 8 |
| Check once halfway | 29/32 | 28 | 43.3 ms | 0 | 7 | 8 |
| Close on delivery | 29/32 | 29 | 45.0 ms | 10.1 ms | 11 | 11 |
| Last receipt in hindsight | 29/32 | 29 | 57.6 ms | 12.8 ms | 13 | 13 |

Medians use accepted drops only. On both cadences only the first setup's opening moved above 67 ms, from 66.667 ms. On ordinary capture the counts by setup changed from 1/1/2/1 to 3/2/3/1 and on slow capture from 1/2/1/2 to 4/2/2/3. Neither cadence saved the required 16.67 ms at the median. Earlier processing cannot recover an absent decision. Advancing the arm would alter later images and contact. This replay issues no commands.

## What evidence is available one image sooner?

The Desk extracts have only 2–3 preceding side samples and a wrist presence flag. Use the displacement and speed of the ball-to-face gap with a visible wrist as a diagnostic. Only 57 shows the motion cue before activation, at −32.11 ms. At 40 ms image age the resulting lead would still be only 45.03 ms against 66.37 ms to 1 mm. A rough check that the top of a circular ball has left its previous patch arrives one read **after** activation on six of eight. It matches the full simulated decision read on 25/32 ordinary and 23/29 slow accepted drops and never beats it on those drops. A radius fit cannot show where fingers are.

| Evidence | Ordinary and slow held descents | [CL872](../cl872_local_contrast/README.md) negatives | [CL1423](../cl1423_wrist_queue/README.md) negatives |
|---|---:|---:|---:|
| Reduced motion cue | 8/8 | 64/80 | 64/80 |
| With outline check | 8/8 | 64/80 | 63/80 |
| First actual paired descent evidence | 8/8 | 71/80 | 70/80 |
| Full guarded decision | 0/8 | 12/80 | 19/80 |
| Of those decisions expedited by batch closure | 0 | 12 | 16 |

First paired descent bought a median 33.3 ms on ordinary capture and zero on slow capture. Neither the reduced cues nor paired descent can stand in for support and identity checks. On each challenge, closing the batch left all acceptances unchanged. Timely true decisions changed from 11 to 12 of 32, and 14 to 14 of 32, respectively. Each challenge repeats eight scenes with stationary waits, carries, hidden support, partial slips, distractors and substitutions. Duplicate identical drops are excluded. Counts do not estimate real rates.

The reduced cues stayed quiet on every stationary record. In the registered sensitivity check, oscillating the apparent gap by half a radius at 8 Hz produced motion cues on 64/64 stationary phase variants. The outline check stayed quiet there but fired on every one-radius variant at either frequency. This perturbs recorded gap values only. No support checks were run on those artificial movements.

**Implication for a first drop.** A one- or two-exchange lead advantage in a mechanical study needs evidence beyond rescheduling these same images. Check the opening and return together at the actual release decision. For future recorded evaluation, independently timestamped wrist delivery, hand separation and exposure would distinguish a real timing opportunity from an earlier false start. Preserve supervision, stops and all existing checks.

## Reproduce

From the repository root with the pinned public Git object present, run the following in one process. The generation command without `--verify` requires a new results path. Six focused tests passed. Final generation used 1.17 Python CPU s, verification .84 s and the initial analysis before the follow-up .81 s, excluding imports and tests.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.continual.first_clearance --verify
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_first_clearance.py
```
