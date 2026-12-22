# Vision 13 · Following a gradual turn of the table camera

[Protocol](PROTOCOL.md) · [Tracker](../../../scripts/continual/bounce_sweep.py)
· [Driver](../../../scripts/bouncing/sweep_score.py) · [Practice](../../../REAL_BOUNCING.md)

SWEEP measures the change in blade position left after subtracting the
image motion predicted from encoders. It follows two successive, aligned
displacements and takes a final bearing when motion slows. Otherwise it
uses the two-view confirmation from [PAN](../vision12/README.md). Both
estimate the smallest rotation from the original surveyed bearing.
They share the same CL694 motor prior, measured-action fit and goal.
Only evaluator code sees the camera schedule and simulator outcomes.

On [development](dev.json), SWEEP scored 59 rises against PAN's 30.
Every stationary and abrupt-turn control had identical issued targets
and rise heights in both versions. For gradual turns the table camera
started moving at 400 ms. The first changed issued target on held drops
was exchange 32–41, counting from zero and including the half-second
stationary prefix. The wrist camera was offset by one tick in either
direction. No physical arm was connected.

## Held results

Each series contains four nominal, four loaded and four mixed-physics
drops. First and repeat use different release seeds. Early counts rises
by 1.5 seconds. After counts qualified rises whose contacts occurred
after the turn finished. Recovery requires at least two such rises.
The frozen and cold controls use SWEEP. Original CL694 lacks turn
compensation, so its gap includes perception and goal changes.

| Series | Mode | Total | Early | 12–20 cm | After | Recovery |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | PAN | 112 | 45 | 76 | 80 | 11/12 |
| First | SWEEP | 132 | 45 | 85 | 99 | 12/12 |
| First | Frozen | 118 | 45 | 77 | 85 | 12/12 |
| First | Cold | 58 | 44 | 18 | 26 | 6/12 |
| First | CL694 | 21 | 21 | 19 | 0 | 0/12 |
| Repeat | PAN | 106 | 41 | 76 | 74 | 10/12 |
| Repeat | SWEEP | 127 | 41 | 84 | 96 | 10/12 |
| Repeat | Frozen | 130 | 41 | 88 | 99 | 10/12 |
| Repeat | Cold | 53 | 45 | 24 | 21 | 9/12 |
| Repeat | CL694 | 20 | 20 | 20 | 0 | 0/12 |

SWEEP won nine and lost three against PAN in the first series. It won
seven, tied one and lost four on repeat. Removing each series' largest
gain leaves +12 and +7 total, +11 and +8 after movement. The binary
recovery advantage was fragile. Only one additional drop recovered in
the first series, and recovery tied on repeat. The benefit over frozen
also reversed from +14 to −3.

| Physics | First PAN / SWEEP | Repeat PAN / SWEEP |
| --- | ---: | ---: |
| Nominal | [38 / 47](nominal.json) | [17 / 41](repeat/nominal.json) |
| Loaded | [28 / 48](load.json) | [38 / 50](repeat/load.json) |
| Mixed | [46 / 37](mixed.json) | [51 / 36](repeat/mixed.json) |

Mixed physics includes weaker drive, delay and changes in gravity, mass,
damping and drag. Seed 17103 fell from 17 to 3. The tracker is an
experimental option in Ready. PAN remains the default. A single bearing
cannot identify arbitrary roll, translation, zoom or a shifted wrist.

## Does restoring motor memory help the next drop?

Each moving SWEEP drop started from the table. A separate release with
seed +10000 started with the camera already turned, new optical history
and the motor fit from that one drop. All 24 second attempts reached two
rises. The first series carried state in memory and scored 142. On repeat,
the driver saved and reopened the actual motor checkpoint, checked every
statistic for exact equality, and compared the same release with a fresh
online learner.

| Repeat second drop | Nominal | Loaded | Mixed | Total | Early | 12–20 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Restored | 45 | 32 | 59 | 136 | 43 | 86 |
| Fresh | 60 | 42 | 61 | 163 | 45 | 97 |

Restoring won three, tied two and lost seven. The worst loss was ten on
the release after 17001. This replicates the transfer cost seen in
[Control 18](../control18/README.md). Preserving a fit is reliable here.
Improvement across attempts remains unresolved. Compare against fresh
starts before attributing progress to memory.

## Reproduction

In the Windows simulation environment with one BLAS thread and GLFW, run

```powershell
python -m scripts.bouncing.sweep_score dev nominal load mixed
python -m scripts.bouncing.sweep_score --repeat nominal load mixed
python -m scripts.bouncing.practice --demo-sweep
$demo = Get-ChildItem runs/practice -Filter *.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m scripts.bouncing.bench_ready $demo.FullName
python -m pytest -q tests/test_bounce_sweep.py tests/test_bounce_ready.py tests/test_bounce_impact.py
```

The Sandbox demo replay verified 120 exchanges and 79 marks, including
10 follow corrections. On its recorded marks the in-memory bus rehearsal
saved 4,400 updates after two attempts and reached 8,800 after restart
and two more. Two isolated comparisons left that count unchanged. The
rehearsal checks return to the measured home, hold and replay. Its
recorded marks cannot establish closed-loop performance. Tests also
interrupt a disposable writer just before replacement and simulate a
failed disk write. Both preserve the last completed fit.
