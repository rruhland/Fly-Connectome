# CL1607 · Which Ready decisions can be compared?

[Locked checks](PROTOCOL.md) · [Reader](../../scripts/continual/ready_receipts.py) · [Grader](../../scripts/continual/ready_receipts_score.py) · [Scores and hashes](results.json) · [Tests](../../tests/test_ready_receipts.py) · [Local review with examples](../cl1611_ready_review/README.md)

**All 2,749 pitch decisions before loss of ordinary side support matched the recorded simulated increments.** The reader now accounts for the recorded absolute limits, an extra final camera batch without a command and interrupted attempts. In 64 constructed timing faults it kept every preceding comparison and made no update. The previous reader learned 63 movements. The one remaining movement already had a lesson.

## A gap between the simulator and the log

The public [Ready writer](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py) can save a final encoder read and one or more camera frames after the last completed exchange. A stop can occur between observation and a write. [CL1450](../cl1450_receipt_identity/README.md) required every camera batch to have an exchange. Its profile importer also lacked a check for the end reason or a side mark processed after the consuming read. These are format and review issues. The physical [Ready snapshot](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py) already tests processing time.

The new offline reader associates each batch with the exact consuming read, including multiple exposures or none. It checks side processing when recorded and verifies wrist stamp and completion order before the existing 68 ms freshness check. It validates the optional terminal feedback and excludes terminal frames from decisions and memory. Contradictory clocks are errors. Gaps, late acknowledgments, unassociated final frames or an interrupted or unknown ending prevent a profile update. For completed records the CL1450 movement identity rules and activation timestamps are unchanged. Only recorded receipts and encoder changes teach the in-memory model. No proposal feeds a later read.

The comparison ends on a logged optical hold or the first missing, unknown or stale reconstructed side position. The last mark in the batch wins. An exposure must be younger than 70 ms. There is no wrist fallback or post-gap recovery in this conservative comparison. The practiced motor's separate optical expiry remains in place. The report intersects a whole-count increment with the absolute pitch limits and ±8° trial window around home. Missing limits yield no comparison. The count scale is 360°/4096. This check does not reproduce device-specific raw rounding or certify physical clearance.

## Direct pitch replay

Use every [CL1442](../cl1442_renew_motion/README.md) history, four installations of eight releases and a wait per cell. These are archived active-camera simulations. The grader adds the simulator's existing ±34-count absolute limit, a zero reference for that window and presence of the delivered optical point to the numeric export. The actor receives the earlier public policy's marks, activation, held reference, three pitch encoders and recorded receipts. The support mask and envelope restrict what the report exposes.

| Surface and recorded profile | Before support check | After support check | Earlier reader with same limit | Late decisions matched | Limits changed, all / supported |
|---|---:|---:|---:|---:|---:|
| Original online | 702 / 702 | 601 / 601 | 700 / 702 | 214 | 156 / 114 |
| Original frozen | 655 / 655 | 555 / 555 | 652 / 655 | 173 | 105 / 76 |
| Livelier online | 900 / 900 | 805 / 805 | 899 / 900 | 303 | 96 / 86 |
| Livelier frozen | 879 / 879 | 788 / 788 | 879 / 879 | 284 | 40 / 36 |

All 128 support cutoffs within the active scoring window agreed with [CL1458](../cl1458_support_hold/README.md). All 16 waits stayed inactive. The separate unmasked audit matched 3,136 decisions, including 442 on first offers. No extra or missing decisions. It used the nonlinear vertical displacement from [CL698's public arm fit](../../scripts/continual/action_identity.cjs) at measured pitch changes relative to the held reference and CL701's nominal pose and roll. The first observed speed uses actual time between the two encoder readings bracketing the estimated crossing. Everything else about the motor and revision gates stayed fixed. The maximum ratio difference versus the actor fell from .000619 to below 1.0 × 10⁻¹². Six one-count discrepancies disappeared without losing any match. All six preceded the cut, including 142001 on both profiles. Nominal geometry reproduces a calculation in this controller. It does not estimate the user's actual grip.

## Interrupted records and measured clocks

Each of 64 online releases was separately replayed from its original profile with three constructed changes. A final feedback read with an extra frame and no receipt preserved all earlier comparisons and the original profile after the movement, on all 64. CL1450 rejected all 64. An explicit timing fault preserved the completed prefix but blocked every lesson. A side processing time 1 ms after the read caused 64 rejections without changing memory. CL1450 learned 63 of 64 in each of these latter two cases. These counts test altered logs. They do not estimate the frequency of bad recordings.

The [Desk 65 public logs](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) supply 205 active reads, 204 delivered side frames, eight batches of two and nine empty reads. Every support flag matched CL1458, with 26 unsupported reads across seven attempts. All seven retained pitch targets at the first loss. Six showed further encoder motion within the next three readings. Attempts 55 and 58 ended on timing discontinuities. These rounded extracts lack absolute targets and limits, stationary camera registration and wrist completion times. No real command reconstruction, physical benefit, new play or release permission follows.

## Reproduce

Use the repository root with the pinned public Git object available. The scorer creates the result once if invoked without `--verify`. The last command accepts a folder of time-ordered numeric drops from one arm and host clock. Omit `--json` for a short summary. Add `--frozen` for a fixed initial profile.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m scripts.continual.ready_receipts_score --verify
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_ready_receipts.py
.venv/bin/python -B -m scripts.continual.ready_receipts saved_drops --json
```

Final grading used 12.65 CPU seconds. An initial run before tightening point and full-vector validation took 11.91 seconds. The desk rows and all four panels remained identical.
