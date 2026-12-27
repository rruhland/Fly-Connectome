# CL1790 · Independent command replay

[Verification protocol](PROTOCOL.md) · [Checker](../../../scripts/continual/fresh_effort_witness.py) · [Court records](court.json) · [Tests](../../../tests/test_fresh_effort_witness.py) · [Checksums](files.sha256)

**All 72 complete game records passed.** The separate court reproduced 37 distinct games comprising 45 points, 29,115 command writes and 527 contacts. Another 35 game records matched the instructions and the full observed evidence of a verified game. This covers 52,353 recorded writes. Repeating a controller's actions independently on a separate court and checking duplicate recordings address different questions. The latter confirms that records sharing a physical replay are equivalent.

Each role executed 28 recorded serves across 24 starts. The first attempts at starts 1, 17 and 19 elicited no playable offer. Start 17 needed a second replacement. The same measured release 6833 appeared in two continuation cards. The number of recorded serves therefore exceeds the number of distinct release IDs. All three roles used matching cards and shots, including these four additional draws. The verifier applies the **recorded** launch instructions. It does not independently derive those instructions from the allocation.

The first checker halted on a discrepancy in policy metadata. The [correction](AMENDMENT.md) and original files remain available. All 25 previously matched inputs and independent point proofs agreed exactly in a complete new run. Eleven tests passed. The two checker processes used 180.46 and 409.55 CPU seconds. Including the four test invocations, the total was 602.20 CPU seconds, excluding hash checks and brief read-only inspections.

## Scope

The checker runs in a separate process. It reads each of the three controller streams only after the runner publishes a complete game by atomic rename. It makes no calls to the candidate, its timing memory or its camera processing. The main study checks controller reissue and compares behavior. This check asks whether the physical command sequences reproduce the logged joint positions and the court's adjudication.

The [CL1777](../../cl1777_rally_reuse/README.md) replay setup supplies a new stock court and TT2260 reactive opponent. The verifier reads the recorded ready state, launches each recorded shot and card, resets the opponent, and applies only the six recorded action components. Each write must stay inside the .8 bound and have a zero sixth component. The first five measured positions must agree exactly at every pre-command read. The tape must stop at the native point ending.

The verifier checks contacts against the physical bodies, compares the event and placement digests, and recounts alternating legal returns from the native event sequence. The opening serve adds zero. A partner miss carries the previous count into the next point, and a received arm fault ends the game. Recounted times, offers, terminal records and scores must agree.

The physical identity includes the ready state and the ordered list of launch cards, shots and actions. One full physical replay suffices for identical instructions only if the entire recorded trajectory also agrees. A second comparison requires exact equality of canonical JSON bytes, including all observations, all actions, events, placements, scores and terminals. It excludes host timings, internal policy requests and the top-level optical update counter, which can differ across roles. A different write always requires a separate replay.

## Record layout and recovery

The checker atomically checkpoints [court.json](court.json) after every file. Each entry pins the compressed input and identifies its proof in the verified map. The proof keeps the first source file, full transcript digest, contact and step counts, event and placement digests, and point-by-point adjudication. The source that first supplies a given proof depends on file arrival order. This cannot change the required observations or physical outcome.

A restart reads the checkpoint, verifies its source and script checksums, retests evidence equality and recounts each finished point before processing the remainder. A partial trajectory never appears as a successful proof. Complete coverage requires all 24 starts for each of updating, original and fixed. Independent replay checks reproducibility in the same simulator. It cannot validate real-world transfer, reconstruct sensor processing, certify safe stopping or establish that the controller learned.

## Reproduce

Run from the repository root. Hash and evidence checks work without launching a simulator.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1790_fresh_effort/witness/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_fresh_effort_witness.py
```

For a new physical replay use a disposable checkout with the protocol, inputs and checker present and its court journal absent. Running with the supplied complete journal checks the stored proofs and exits. Do not disable assertions. CPU timing and the first available file for each shared trajectory affect the journal hash.

```sh
(ulimit -t 1050 && taskset -c 3 .venv/bin/python -m scripts.continual.fresh_effort_witness)
```

## Why the first run stopped

The [initial checker](initial.py.txt) treated an unanticipated game-level field as physical evidence. After 25 completed files, updating and original on index 8 had identical physical records but different end-of-game counts of optical updates, 69 and 59. The [initial checkpoint](initial.json) still contains the proof mapping for those 25 files as recorded at that time. Its pin for the active checker corresponds to the archived initial.py.txt. The [amendment](AMENDMENT.md) leaves the optical count to the controller reissue audit. The new comparison continues to include every observation and all point fields except host timing records. The revised process began again from an empty journal with 1,050 CPU seconds available after the original 180.46 seconds.
