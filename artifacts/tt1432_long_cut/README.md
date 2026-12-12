# Verified control windows before onset

On [TT1430](../tt1430_mixed_cuts/README.md) rows 10, 18 and 21 the first racket contact occurred 35, 34 and 33 controls after the earliest cut. The 32-control grader ended too early. The [longer grader](../../scripts/experimental/tt1432_long_cut.py) allocates 40 controls and moves the feedback parameters after those controls. It retains rate clipping, motor dynamics and the table latch.

All 82 original contact flags and awards now match from −6, including 46 legal returns. All observed separation velocities agree to 1e−7 m/s. The 82 scoring calls took 1.78 CPU seconds excluding imports, compilation, snapshot creation and reading records. Use `tt1432_long_cut.load(m)` with `measure(a,sim,c,latch,commands)` for this phase. Commands must have shape (batch,40,5).

[Results](summary.json) · [Tests](../../tests/test_tt1430_mixed_cuts.py)
