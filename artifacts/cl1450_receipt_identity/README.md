# CL1450 · One arm update for a repeated movement

[Protocol](PROTOCOL.md) · [Offline adapter](../../scripts/continual/receipt_identity.py) · [Grader](../../scripts/continual/receipt_identity_score.py) · [Pinned results](results.json) · [Tests](../../tests/test_receipt_identity.py)

**The adapter preserved all 1,602 [CL1444](../cl1444_renew_stream/README.md) pitch proposals and removed the extra 25 arm updates after release 142017.** It accepted both records with different camera evidence and learned their common movement once. Final coefficients, covariance, response inputs and the next recorded movement forecast agreed with the independently reconstructed simulation profile within 4.45 × 10⁻¹⁶. The CL1444 reader and original profile importer are unchanged.

## Offline use

Start with a directory of ordered, non-demo Ready v3 numeric JSON records. Keep the history outside it. Use one arm, cadence and continuous clock session. The second command below continues from the first on later records.

```sh
python -m scripts.continual.receipt_identity saved_drops --save history.json
python -m scripts.continual.receipt_identity later_drops --resume history.json --save later_history.json --json
```

The adapter writes a new file only after the whole input folder succeeds. It refuses to overwrite an existing file. The saved state includes the ordinary arm profile, last active record's end time and the identities of accepted active records. A plain arm profile lacks the earlier optical identities. Reconstruct from the original numeric files to start this format. Use a fresh history if the clock restarts.

1. Replay each record on the prior arm profile using CL1444's usual activation, expiry, timing and receipt checks. No long-term change is made during replay.
2. For matching only, round relative exchange times to microseconds and pitch command and encoder displacements to billionths of a degree. Check the full sequence, retaining pauses and the recorded tail. The learner uses the original floating-point values.
3. Combine the movement identity with the ordered side-camera blade and ball measurements and valid wrist availability flags. Ignore filenames, labels, clock origin and camera timestamps when identifying an otherwise matching sequence. Timing still matters for the forecasts and validation.
4. Reject a matching movement and optical sequence as a repeated record. With distinct optical evidence and an already learned movement, return the proposals and mark the lesson as `repeated movement`. Advance record history without adding arm weight. A new movement receives the upstream exact fingerprint check and a normal profile update. Inactive records do not change state.

The adapter is for reviewing local numeric records. It has no device interface, independent release decision or absolute hardware limits. The output does not authorize physical motion.

## Retention and the next prediction

The primary comparison used the eight online histories of [CL1442](../cl1442_renew_motion/), each with eight active releases and an inactive wait. Save and restore halfway through each history reproduced all remaining outputs and arm states. The adapter's arm inputs agreed with the actor during the recorded releases within 3.34 × 10⁻¹⁶. We independently rebuilt the simulation profile from the original issued and measured pitch sequences. Only the grader used those traces. To check the resulting forecast without adding any lesson, we used the first active movement from the corresponding [CL1419](../cl1419_untouched/README.md) room.

| History | Active records | Movements learned | Unchanged proposals | Worst next increment discrepancy |
|---|---:|---:|---:|---:|
| CL1420 conditions | 32 | 31 | 702 / 702 | 4.45 × 10⁻¹⁶° |
| CL1434 conditions | 32 | 32 | 900 / 900 | 3.34 × 10⁻¹⁶° |

In room 1 of the original surface conditions, releases 142015 and 142017 had different observations but the same 55 exchanges of pitch displacements. Elapsed times differed by up to 2.84 × 10⁻¹¹ ms after export. CL1444's additional write changed the largest coefficient by .004666, a response input by .001640 and a predicted joint increment by .005401°. The repeat came last, so it could not affect subsequent releases in that history. This tests agreement with the simulation's weighting rule. It does not establish an improvement in play or physical prediction accuracy.

## How often did matching fail?

- Across 84 development sessions in nine studies, 658 of 756 records were active. A 24-hour shift preserved every movement and optical identity. The old exact elapsed-time fingerprint changed on all 658. Moving the last read by 1 ms or changing one command by a single encoder count changed every movement identity.
- The 658 active records yielded 531 distinct quantized movements and 558 combined records. The independent grader found no merges of different quantized command or encoder sequences and no splits of an identical sequence at the same cadence. Of the 92 repeated movement groups across conditions, 25 included different optical records. Only one included different release seeds. That pair was the only repeat within a session. Shared starts across alternative players are correlated.
- All 18 [public Desk 65 movements](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) had distinct movement identities. All survived the same clock translation and distinguished both perturbations. The public CSV supports movement checks only.

**Limits.** A different optical sequence does not prove a new physical attempt. Separate attempts with identical observations and movement would be indistinguishable and rejected. A change in camera timing alone does not distinguish them. Likewise, a changed mark on a copied record can look like a distinct observation, but cannot write the repeated movement again. Rounding has boundaries. In the constructed example, moving a read from 33 ms by .49 µs leaves its identity unchanged and .51 µs changes it. Real logs close to such a boundary may separate after a clock conversion. More generally, a truly repeated physical movement may supply useful additional experience. This opt-in adapter deliberately gives it one update history to reproduce CL1442.

Run `python -m scripts.continual.receipt_identity_score` and `python -m pytest -q tests/test_receipt_identity.py`. Grading CPU 18.06 s. Seven tests passed.
