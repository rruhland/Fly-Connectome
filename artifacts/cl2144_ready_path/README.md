# CL2144 · Read the arm's actual response in a browser

The [browser reader](../../scripts/continual/ready_path144.js) matched the Python reference on all 128 simulated histories. It recovered **2,698 intervals in 97 eligible attempts** and skipped 31 interruptions. It has no device, network, storage, launch or movement interface. It neither trains a model nor evaluates bounce quality.

[Protocol](PROTOCOL.md) · [Audit](audit.json) · [Reference output](example-paths.json) · [Checksums](files.sha256)

## Integration

Include the JavaScript directly in the containing offline page. Call it synchronously with an array of decoded UTF-8 JSON strings in chronological order. Only use explicitly selected numeric Ready v3 copies. The reader receives neither file names nor directory access.

```js
const report = globalThis.readyPath144.review(texts);
```

* `paths` contains only eligible movement histories in input order. Each object has exactly `sampled`, `positions`, `acknowledged` and `issued`. Times are seconds relative to the first sample in that file, including the initial wait in the origin. Vectors are shoulder lift, elbow flex and wrist flex, rounded to nominal counts of 2π/4096 radians with ties to even. Positions are relative to the first active encoder reading. Targets are relative to the first active reference.
* For each interval i, use the sample at i, the target actually acknowledged at i, then the position at i+1. One additional sample closes the final interval. There is no invented endpoint or credit for an unobserved last action. A logged terminal read can close a transition without a write. Retained targets still permit a movement observation.
* `files`, `eligible`, `skipped` and `intervals` count inputs, returned paths, omitted inputs and measured intervals. `interrupted` counts attempts classified incomplete by the strict reader, including clock faults, substitutions, late receipts or missing activation evidence. `inactive` counts attempts with no activation, which can also have an interruption. `synthetic` reports the common declared type. The original reader treats an absent flag as false.
* `offers` gives one entry per input with 1-based `index`, `eligible`, `intervals` and `reason`. A successful entry has a null reason. Otherwise the first fixed reason is shown. No observed movement, a failed final cycle or a missing activation can yield zero intervals. An entirely ineligible, well-formed batch returns an empty paths array. Filter offers by eligibility to align them with paths.
* A malformed file, mixed provenance or invalid chronology throws one fixed error and returns **no batch**. No earlier import is carried over. The caller should check file sizes before reading, handle decoding failures, avoid displaying raw input and check that the report has eligible paths before using them. Neither the input nor the returned movement histories should be uploaded.

## Compatibility and limits

Accept 1–32 files of at most 32 MiB each and at most 64 MiB combined. Use UTF-8 JSON without a text byte-order mark, depth up to 96. The designated observation and event arrays have a 10,000-row maximum. Reject duplicate object keys, nonfinite numbers, mismatched integer status fields, demo mode, incomplete schemas and incompatible joint order. Constrain input to one reactive PAN session and a stable held reference. Use the original `desk1`, `pause2` and `react1` profiles. A non-synthetic copy must include a start time. Attempts must not overlap, including skipped ones. These are format and consistency checks. They cannot establish identity, calibration, origin, session completeness or whether a physical release occurred.

Checks mirror the [strict Ready reader](../../scripts/continual/field_receipts.py) and [session continuity](../../scripts/continual/ready_transfer85.py). The numeric conversion matches [CL2122 observations](../../scripts/continual/motion_school122.py). Absolute poses, gripper, home references, camera data, summaries, saved model weights and outcomes stay out of the returned pathway. There is no partial-reader mode. The browser has stricter size, depth and numeric bounds on the entire document, including unused metadata.

## Reproduce the comparison

Use the three [public simulated copies](../cl1952_field_receipts/example) in order. [001](../cl1952_field_receipts/example/001.json) and [002](../cl1952_field_receipts/example/002.json) give 56 and 55 intervals. [003](../cl1952_field_receipts/example/003.json) is interrupted. The [independent output](example-paths.json) contains all four pathway columns and all report fields.

The [audit](../../scripts/continual/ready_path144_audit.py) evaluates JavaScript in a Node context without page or I/O globals. It checks the original examples as one session and each of 128 CL2132 ordinary and higher 16/8 carry histories individually because those clocks restart. Python and JavaScript agreed on every output value. These are known development examples. No private input, real device record or physical trial was used. The [tests](../../tests/test_ready_path144.py) cover synthetic malformed files, repeated wrist observations, idle gaps, terminal reads, mixed sessions, size limits, skip status and redacted errors. The production audit took 4.83 CPU seconds including Node, excluding tests and initial imports. Node v24.19.0 and the repository Python environment were used.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.ready_path144_audit
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_path144.py
sha256sum --quiet -c artifacts/cl2144_ready_path/files.sha256
```
