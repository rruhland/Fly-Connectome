# CL1611 · Review Ready drops locally

[Download the offline ZIP](ready-review.zip) · [Usage](USAGE.md) · [Example report](example.html) · [Locked checks](PROTOCOL.md) · [Reader](../../scripts/continual/ready_review.py) · [Packaging and verification](../../scripts/continual/ready_review_score.py) · [Tests](../../tests/test_ready_review.py) · [Results and hashes](results.json)

**Unpack the ZIP and run `python -B review.py example` from the extracted folder.** The three simulated drops demonstrate two accepted movements and an interrupted third. For local files, substitute the path to one chronological session of saved non-demo Ready v3 drops. Add `--html` to print a standalone report. The reader needs Python 3.10 or newer and NumPy. No checkout change, launcher, hardware connection, device setting, saved motor profile or network access is required. The reader writes no files. Keep local reports and original data private.

The report runs the [CL1607 pitch comparison](../cl1607_ready_receipts/README.md) twice on the same recorded joint references, marks and camera delivery times. Only one profile updates between drops. The columns distinguish an opening outside the practiced range, disappearance of ordinary side support, a logged optical hold, a timing fault, clipping at the recorded limits, further encoder motion and changes caused by earlier arm updates. An opening uses the largest single pitch-axis target change on the activation read. The short movement check looks at up to three further readings after the first unsupported read. The report emits relative counts and aggregate motion only.

## What survives moving the saved history?

All eight [CL1442](../cl1442_renew_motion/README.md) online histories were replayed after moving the clock origin 30 days and changing all five joint origins. Constructed six-axis records include a fixed gripper, explicit status and processing timestamps and shifted limits. Synthetic clocks respect the recorded camera batches. Observed pitch displacements stay fixed. All 3,204 proposal vectors before the support cutoff filter matched the corresponding original replay, with no missing decision, changed cutoff or proposal displacement on either profile. All eight waits stayed inactive.

| Saved online history | Supported comparisons | Changed with past movement updates | Later releases changed | First offers changed | Further pitch motion after loss |
|---|---:|---:|---:|---:|---:|
| Original surface | 601 | 189 | 28 / 28 | 0 / 4 | 27 / 32 |
| Livelier surface | 805 | 204 | 28 / 28 | 0 / 4 | 32 / 32 |

In total 393 of 1,406 retained decisions depended on prior arm updates. These are conditional differences at recorded histories. An alternative motor would have generated different future evidence. This comparison cannot measure new powered hits or improved play.

**First-drop mismatch on the recorded arm.** In the public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) Reactive 8 readings, the largest first pitch step was .88–1.49°. All eight exceeded CL1442's eight-count step of .703° after allowing for rounding. These extracts lack absolute positions, full marks and local timing metadata. The report was tested on simulated numeric exports and constructed interruptions. Running it on complete local records remains unverified. Neither movement through a hold nor a lack of measured movement establishes paddle stillness.

## Reproduce

From the repository root with the pinned public Git object present, run the commands below. The verifier rebuilds the archive in memory, extracts it in a temporary folder without PYTHONPATH and compares console text and HTML bytes to the repository commands. It also checks that no extracted file changes and a corrupt record fails without echoing its name or contents.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m scripts.continual.ready_review_score --verify
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_ready_review.py tests/test_ready_receipts.py
```

Final generation and verification used 8.82 and 7.74 CPU seconds. An earlier build before wording changes took 12.01 seconds. The integrated test run for CL1607, CL1611, CL1444, CL1450 and CL1451 passed 35 tests in 6.76 CPU seconds.
