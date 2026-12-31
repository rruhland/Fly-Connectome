# CL1948 · What the shoulder readings identify

**Keep the signed response as a simulation stress case.** The [Desk 65 recordings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) establish a reproducible early counter-motion in the encoder on the later command family. An onset waveform independent of the commands, added to a shoulder whose own step response cannot reverse, beats the [CL1939](../cl1939_directional_response/README.md) signed model on both early criteria. Both fit the signs. The records cannot distinguish a direct shoulder reversal from initial load, unobserved motion before activation or coupling. No physical operation or change to the player.

## The relevant pairs

Take the start reading as zero, then count reads after each issued reference. Six pairs share all three shoulder increments through read 3. Four match on all three pitch axes. Three of those four differ by one shoulder count at read 3 (42/44, 46/48 and 46/50), and 48/50 agree. A one-count change in the first wrist command (54/58) leaves both shoulder readings at +1. The only elbow contrast (45/47) differs by one count in the **third** elbow command, with shoulder readings +2 and 0. No pair varies the elbow alone over the first two writes. Even the direct shoulder comparison 51/53 differs only at the third write through this read. Both shoulder readings are +1.

The elbow change precedes the third reading by only 24.238 and 23.324 ms after estimated acknowledgment. Holding both trajectories out, fit the constrained coupled model to the other 16. Swap just the elbow input on each recorded clock. At an assumed 25 or 30 ms delay it has zero effect by construction. At 20 ms the estimated contributions are .016 and .012 count. Thus these models fail to explain that two-count gap through the one command that differs. This gives little leverage on coupling from the earlier, larger commands. Timing assumes acknowledgment at read time plus the four logged exchange durations. The actual servo and encoder sampling times remain uncertain.

## Out-of-trajectory prediction

Follow the [protocol](PROTOCOL.md) on IDs 41–50 predicting 51–58, without correcting from target readings. Average each motion equally. Errors are mean absolute **shoulder** counts. Early covers the first five increments, middle the positions at reads 3 and 4, late all positions after read 8. Signs compare the third change before and after rounding predicted positions to nearest count from zero. The last column refits on all 18 excluding every trajectory with the same first shoulder increment as the target (seven groups, retrospective).

| Model | Early | Middle | Late | Signs /8 | Rounded /8 | Grouped early |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | .856 | 2.891 | 3.024 | 0 | 0 | .732 |
| Signed | .524 | .946 | 2.726 | 8 | 0 | .465 |
| Nonnegative self | .574 | 1.095 | 2.732 | 8 | 0 | .454 |
| Coupled, free or constrained self | .726 | .846 | 2.431 | 0 | 0 | .477 / .457 |
| Nonnegative self plus onset | .436 | .769 | 2.789 | 8 | 0 | .363 |
| Split negatives before and after reversal | .459 | .655 | 3.020 | 8 | 0 | .435 |
| Average by read alone | .300 | .488 | — | 8 | 8 | .412 |

The average uses no commands. Every later trace has a +1 third increment. Signed, onset, history and average each get 13/18 signs under grouped exclusion. The onset advantage over signed remains at least .085 early and .164 middle when dropping any one evaluation trajectory. Across recorded clocks with 20–30 ms additional delay, early error spans .521–.535 signed and .432–.456 with onset. The coupled fit improves late error but fails the chronological sign criterion. Splitting by reversal also helps early and costs late accuracy. Command sign, elapsed time and movement history co-vary.

In a diagnostic query, retain only the observed shoulder commands and subtract the prediction under zero input. At read 3 the mean effect is +.111 signed, −.518 with onset and −.688 with constrained coupling. The latter assigns +1.128 to elbow and +.037 to wrist. The onset model instead predicts +.906 even with zero input. These divergent extrapolations lack physical labels. All 18 traces open negative on all three axes, leaving a positive start untested.

## Quantization and the rest assumption

A nonnegative causal step response from rest sums to a nonpositive position whenever all shoulder increments so far are nonpositive. A fixed encoder offset followed by any monotone quantizer preserves that ordering against the initial reading. At read 3 **10 of 15** such trajectories are positive, two by two counts. At read 4 the figures are 10 and five. Static rounding alone cannot explain this. A positive change can still occur while the position remains negative, accounting for the constrained model's high sign score. Unknown initial tracking error, drift, play, variable sampling and sensor noise are outside the ordering argument.

A supplementary exact rounding check intersects all intervals of phase that round the predicted positions to their observed counts, including the zero start. The signed mean third change is only +.197 count. A common phase interval .087 count wide can explain reads 1–3 of all eight traces, versus .165 for onset. At read 4 each model matches the first four readings in just five trajectories even allowing separate phases. Widths measure compatibility, without assuming random independent phases.

Seek independent variation of earlier commands with matched preactivation histories and timing before attributing the effect. Until then, keep alternative transients in simulation. The 18 known development traces and overlapping pairs do not provide independent replications.

## Reproduction

From the repository root, retain [CL1860](../cl1860_desk_transfer/README.md) inputs, the pinned public git object and the archived outputs. The two modules verify the records and fits without writing. The first also reproduces CL1939 signed forecasts. The second adds the paired clock swaps and fixed-phase diagnostics.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.shoulder_support_score
.venv/bin/python -m scripts.continual.shoulder_support_phase
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_shoulder_support.py tests/test_directional_response.py
sha256sum -c artifacts/cl1948_shoulder_support/files.sha256
```

[Code](../../scripts/continual/shoulder_support.py) · [Detailed results](results.json.gz) · [Summary](summary.json) · [Timing and phase](phase.json) · [Tests](../../tests/test_shoulder_support.py) · [Input hashes](sources.sha256)
