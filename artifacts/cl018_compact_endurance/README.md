# CL018 · Keeping the ball up with a single compact wrist camera

[Paired replay](compact.mp4) · [Protocol](PROTOCOL.md) · [Results and tape hashes](results.json) · [Runner and scorer](../../scripts/continual/compact_endurance.py) · [Tests](../../tests/test_compact_endurance.py)

On these four first releases, within-drop adaptation kept the ball up for all 12 simulated seconds under both native and changed dynamics. The same first movement with those updates disabled lost every ball by 5.75 seconds. Both arms still used visual feedback. The disabled updates covered tilt, gravity and rebound together.

| First motion and feedback | Native flights from release | Changed dynamics | Active at 12 s |
|---|---|---|---:|
| Table timing | 36, 37, 36, 4 | 35, 38, 38, 3 | 6/8 |
| Fixed 50 ms | 36, 36, 37, 36 | 35, 38, 38, 35 | 8/8 |
| Ramp then table timing | 36, 37, 37, 36 | 35, 38, 38, 35 | 8/8 |
| Same ramp with updates blocked | 12, 8, 17, 10 | 11, 10, 11, 9 | 0/8 |

The ramp with updates adds four runs of at least 30 on each panel over the blocked control, passing the registered test. It adds zero over fixed 50 ms. Keep that simpler timing as a control. [CL017](../cl017_compact_switch/README.md) already found insufficient improvement in first-rise error on changed dynamics. All award totals matched the independent count of uninterrupted qualified flights from the first impact. Counts at cutoff are lower bounds. These are bounce flights, separate from table returns.

We extended the 23 surviving CL017 tapes at command 270, keeping all nine early losses. Each prefix was reconstructed in native physics from saved public sightings, encoder and reference observations, checking actions, physical state records and adaptive state. The full 17,807 commands including 9,975 new ones were checked by public reissue and independent native replay with contact and clearance checks. Minimum modeled blade to gripper gap was 2.5004 mm. Four workers consumed 620.45 CPU seconds in total, excluding the film. The unmodified CL017 files hold the original observations. The corresponding compressed files here hold the suffix observations and complete joint tapes, events and verification.

The two panels share four release seeds. Each changed condition uses one combination of gravity, ball mass, paddle mass, actuator gain and drag or contact dynamics. This is a follow-up on the same releases. The camera uses a supplied survey, known ball size and a 384 × 288 wrist RGB image at 60 Hz. The bounce objective, controller structure and movement ramp are supplied. No prior bounce trials were loaded. No evidence here that carrying table estimates beats simple timing, that the controller discovered bouncing, that learning persists into another task, or that physical hardware will reproduce the result.

The [film](../../scripts/continual/compact_film.py) shows the first changed release, chosen after scoring, at normal speed. Both views start from the same contact. The spectator camera, ball marker and labels are for display only. The smaller images show the wrist input. Film generation rechecks the two RGB streams, actions, final state and records. The right image holds after the loss.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# To regenerate trials in a clean output tree with CL017 present
# for slot in 0 1 2 3; do .venv/bin/python -m scripts.continual.compact_endurance "$slot" & done
# wait
.venv/bin/python -m scripts.continual.compact_endurance report
.venv/bin/python -m pytest -q tests/test_compact_endurance.py
.venv/bin/python -m scripts.continual.compact_film
```
