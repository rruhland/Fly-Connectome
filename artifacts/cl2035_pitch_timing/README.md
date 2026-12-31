# CL2035 · A forecast of earlier motion did not tell the learner how to move

**Reject the opening rate correction.** With the earlier actuator the first five measured positions were forecast to .338 counts of error vs 1.537 originally. Acting on that information increased the distance from the intended nominal response to 1.835 counts. The simulated arm lost three net powered pairs. With a later actuator the forecast also improved and the number of pairs stayed flat. Keep the observation and learn how all three joint rates should depend on it in a future test.

[Protocol](PROTOCOL.md) · [Attribution plan](MECHANISM.md) · [Public timing update](../../scripts/continual/pitch_timing35.py) · [Responsive simulation](../../scripts/continual/pitch_timing35_run.py) · [Report](summary.json) · [Tests](../../tests/test_pitch_timing35.py)

## How a learned estimate changed the next release

Use the first five encoder measurements after a positive command, the actual acknowledged target changes and the historical nominal step fit of [CL2019](../cl2019_receipt_court/README.md). Fit one time shift from the derivative of the expected response, limited to one read. Each axis contributes opening sensitivity only until its first actual decrease. The first usable activation fixes this timing estimate for future offers. [CL2031](../cl2031_pitch_field/README.md) showed it can transfer between offers.

The intervention subtracts the estimated timing lead times the change in the positive component of each direct pitch rate proposal before lateral steering. It leaves the CL1992 steering target, tracking of denied lateral displacement, receipt checks and ordinary integer limits in place. This is one particular direct feedback law. No rehearsed trajectory, hidden labels or deployment search. Both the primary CL2026 static readout and the CL1992 stock side comparison retain their usual optical and lag updates. Each gets a zero-shift control, the learned estimate and its reversal. Zero-shift controls reproduce every original proposal and activation on their own public histories. All roles agree before an estimate is available.

Use 16 fresh development installations of eight offers, tested under four arm models on identical launches and camera schedules. Four A, two B and two restored A releases with jittered paired projections. The timing alternates share the historical fitted model's construction. Desk uses CL1953 with the original directional transient and settling. See the [CL2031 protocol](../cl2031_pitch_field/PROTOCOL.md) for observation and scoring. The simulator alone evaluates hidden contacts and reissues each distinct command tape to verify every dense sample. All 128 offers count under each assumption, including 13 waits. The 115 activations were all before first encounter. No hand rendering or real camera images, live software, device settings or protected starts.

## The arm received the correction

Measure error against the next five rounded readings on the **zero** trajectory, using only its confirmed targets to predict motion. For a separate test of compensation, keep the nominal forecast on those targets fixed as a reference. Measure the actual shifted trajectory at the same times. The reference is a mechanical check, never a policy input. Table entries are mean absolute errors in encoder counts. Only later windows with five shared transitions are eligible.

| Body | Windows | Mean shift in reads | Nominal error | Adjusted prediction | Reversed prediction | Actual motion vs nominal reference |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 99 | −.033 | .247 | .237 | .262 | .279 |
| Earlier | 99 | +.951 | 1.537 | .338 | 3.018 | 1.835 |
| Later | 99 | −1.000 | 2.051 | .398 | 3.825 | 2.094 |
| Desk | 98 | −.615 | 1.689 | .997 | 2.788 | 1.739 |

On the first use with the earlier response, prediction improved from 1.575 to .320 while movement error reached 1.870. Later uses gave 1.529 to .341 and 1.829 respectively. In all 99 affected earlier offers the rounded movement had already changed before the baseline second encounter. Median time from first differing target to first differing measurement was one read. On the later arm 87 offers changed a command, 68 had different rounded feedback before that encounter and the median delay was three reads.

In earlier room 14 on offer three, the static control started with reference offsets [4, 4, 4], [4, 12, 4], [0, 16, 0] in shoulder, elbow and wrist counts. The learned delay of .973 read produced [0, 0, 0], [4, 4, 4], [8, 8, 8]. The second feedback had become [2, 2, 2] instead of [3, 7, 3]. The delayed movement changed the controller's subsequent inputs and the joints lost their relative timing. Three powered returns became zero. Over 114 common in-window second encounters on that body, mean local lift fell from 191 to 144 mm/s and mean contact moved from 433 to 447 ms.

## Powered play

Count consecutive qualifying returns from encounter two before expiry. Upward blade speed must exceed 50 mm/s. Both ball rise and signed gap from the moving face must clear the height at the **same** simulation sample. The first three columns give openings / pairs / triples for the primary static readout. Stock pairs use the same timing roles in zero / learned / reversed order.

| Body | Zero, 45 mm | Learned, 45 mm | Reversed, 45 mm | Pairs at 50 mm, zero → learned | Stock pairs at 45 mm |
|---|---|---|---|---|---|
| Nominal | 56 / 24 / 12 | 57 / 24 / 14 | 56 / 24 / 10 | 22 → 22 | 24 / 24 / 24 |
| Earlier | 52 / 21 / 5 | 46 / 18 / 4 | 51 / 21 / 6 | 17 → 15 | 18 / 16 / 21 |
| Later | 62 / 30 / 14 | 64 / 30 / 11 | 53 / 20 / 11 | 27 → 26 | 25 / 28 / 19 |
| Desk | 71 / 35 / 16 | 71 / 33 / 15 | 63 / 30 / 16 | 30 → 30 | 32 / 31 / 25 |

* Earlier gained three pairs, displaced six and tied on 81 of the 99 changed trajectories by consecutive power count. First use gave three pairs either way, subsequent activations 11 vs 14 zero. Later gained one and lost one. Desk gained two and lost four. The learned static readout made 1, 1, 4 and 10 runs through four in the above order. No role reached eight with simultaneous clearance.
* Conventional 45 mm absolute rise alone, ignoring moving separation, gave static pairs 33 → 33, 26 → 25, 37 → 38 and 44 → 43. The apparent later-arm improvement disappeared when accounting for the moving face.
* On the earlier body measured rapid turns fell from 3.04 to 2.82 per second and jerk per speed from 391 to 382 per second squared. Matched first 15 reads within 10% measured speed gave 378.3 to 378.6 on 71 offers. Path over the 500 ms after expiry fell from 4.14 to 3.74 counts. The corresponding later-body whole-window changes were 3.51 to 3.41 turns/s, jerk per speed 393 to 395 and held path 3.93 to 4.18 counts. These tests do not establish comfortable or safe physical motion.

[Summary](summary.json) keeps all initial, subsequent, moved and restored scores, the first exact action and feedback changes, matched early motion and lost outcomes. Performance vectors list total powers and runs through 1, 2, 3, 4 and 8. Motion vectors list speed, jerk, jerk per speed and rapid turns per second over five axes. The 98-window Desk comparison has 15 first uses with complete coverage. These are development simulations only.

## Reproduction

Use the CL2031 dependencies from the repository root. Each module verifies existing outputs. To regenerate in a separate clean copy with both Markdown plans retained and generated results absent, append `--record` to the two research modules.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_timing35_run
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_timing35_report
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_pitch_timing35.py
sha256sum -c artifacts/cl2035_pitch_timing/files.sha256
```

Twelve tests passed. The four simulation and reissue passes took 166.847 parent-process CPU seconds in aggregate, excluding compiler subprocesses, reports, tests and inspection.
