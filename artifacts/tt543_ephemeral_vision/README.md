# TT543 — Use a fresh stereo image without rewriting motor history

A genuine supplemental image can change the current joint command without changing what the direct motor remembers. That distinction is real, but removing the history pathway is not enough to preserve the original arm's good strokes. Do not promote this variant.

## What changed

Every clock advances an unmodified TT503 actor on the original even-phase camera track (including its normal propagated odd packets), with the actually reached encoders and reference. On a TT537 shutter-approved odd clock with a usable real stereo estimate, the actor briefly forks its *pre-clock* observation latch, sensor age/last observation/previous encoder and seven-sample phase history. It issues the current direct command read out from that scratch state using the better-timed observation, then discards the scratch state. Joint rates, joint limits, camera schedule, camera estimator, original phase-bank weights and opponent are unchanged. There is no planner, online fitting or referee timing in the actor. The live learned history still sees the physically altered body, so it need not follow the stock game's later history.

This differs from TT521's nominal-reference shadow. TT521 changed how the reference is integrated for an inclination action. Here both motor readouts always use the real encoder/reference stream, and only the persistence of supplemental optical input is removed. The supplemental camera track keeps its own optical state so its odd exposures are correctly timed.

On an exact native reissue of the complete original 7525 fault, the inherited command matched all 130 signed controls, including all 65 even controls. The ordinary coupled shutter controller queried on the very same signed physical path changed 9 of those 65 even commands. Eighteen added observations changed all 18 immediate proposed odd commands here (15 by at least .02 normalized units in one axis). The even RGB stream, native events and placements remained exact. This witness isolates history conditionally; the live tests below always execute real commands.

## Reproduction

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt543_ephemeral_vision seal
python -m scripts.experimental.tt543_ephemeral_vision play --core 0
python -m scripts.experimental.tt543_ephemeral_vision report
python -m scripts.experimental.tt543_signed_witness --core 0
python -m pytest -q tests/test_tt543_ephemeral_vision.py
```

## Complete physical results

The first five are deliberately selected known opening outcomes. The other four are untouched by this sensor treatment before this test, but are previously played ordinary assignments. They were enrolled from the independent TT532 stock archive, using a fixed rule of the first two complete paid controls per width with two to six returns. They are not a fresh benchmark. All nine openings were exactly matched by signed arm commands through the initial far strike and by measured incoming flight. All roles completed the point on a real arm fault. There were no no-feeds or opponent misses in these points. This is first-point play, not streaks carried across point boundaries.

| Original release | Case | Original TT503 | Coupled shutter | Immediate-only shutter |
| --- | --- | ---: | ---: | ---: |
| 7525 | Known shutter rescue, compact | 0 | 8 | 4 |
| 6725 | Known shutter rescue, lateral | 0 | 19 | 1 |
| 9908 | Previously paid, lost to shutter | 4 | 0 | 0 |
| 8535 | Previously paid, lost to shutter | 4 | 0 | 0 |
| 4416 | Previously paid, lost to shutter | 4 | 0 | 2 |
| 11225 | Ordinary compact control | 2 | 1 | 8 |
| 3465 | Ordinary compact control | 5 | 1 | 1 |
| 7465 | Ordinary lateral control | 4 | 6 | 1 |
| 9449 | Ordinary lateral control | 2 | 2 | 3 |
| **Ordinary control median** | Four unrelated paid starts | **3** | **1.5** | **2** |

Both shutter opening rescues still paid under immediate-only vision and both drew real powered answers. 7525 also returned its answer. Only one of the three earlier shutter opening losses was repaired. The recovered 4416 opening drew a real reply that also paid. 9908 and 8535 still touched and faulted into the arm's own half. This is evidence that immediate joint action can cause a formerly paid shot to fail even while its motor history remains uncontaminated on a common causal path.

All four independent openings remained paid with powered replies. The new arm faulted on the second ball of 3465 and 7465 during free play. Those second balls had changed upstream trajectories and were not themselves matched losses. To test whether it could still play the *old* second balls, a separate causal intervention replayed the original signed prefix through each second far strike, then handed all control to the test actor until actual settlement. All four second physical arrivals were identical to their archived stock equivalents and were legal and answered in both shutter modes. The immediate-only third return paid on three of the four resulting paths. These conditional tests cannot substitute for real continuation in free play.

The predeclared gates required two repaired old openings and no loss in ordinary control median. Both failed, so there was no new assessment enrollment and no threshold tuning.

| Timing over the four free ordinary points | Original TT503 | Coupled shutter | Immediate-only shutter |
| --- | ---: | ---: | ---: |
| Controls | 1,735 | 1,483 | 1,689 |
| Genuine odd images | 0 | 265 | 336 |
| Mean full CPU per control | 12.45 ms | 15.18 ms | 16.78 ms |
| Mean full wall per control | 12.48 ms | 15.26 ms | 16.84 ms |
| Mean elapsed wall to command | 8.49 ms | 11.31 ms | 11.82 ms |
| Mean motor readout CPU | 0.252 ms | 0.266 ms | 0.339 ms |
| Full CPU per control above 16.67 ms | 43.4% | 58.5% | 60.2% |

Rendering, actual physics and ordinary bookkeeping run on a CPU in this benchmark. Differences in trajectories cause different exposure and opponent compute workloads. These timing figures are not a guarantee of real-time control or an isolated estimate of scratch state copying.

[Pre-registration and source hashes](protocol.json) · [Exact opening/second-return outcomes and timing receipt](results.json) · [Signed native/CAD verification](signed-witness.json)

The independent witness reissued all six complete signed action tapes on the restored 4416 and still-lost 9908, without camera or near actor. All events, placements, earned times and powered deliveries matched exactly. It observed 14,281 native CAD samples plus terminal configurations and no physical penetrations.
