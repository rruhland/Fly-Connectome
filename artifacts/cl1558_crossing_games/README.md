# CL1558 · The correction gained one game and shortened two

**Keep the earlier rolling player.** On eight fresh paired development starts the correction reduced total returns from 24 to 23 and median from 2.5 to 2. One immediate failure each. The [CL1556](../cl1556_crossing_transfer/README.md) isolated gains did not carry through complete reactive play. Removing the largest gain leaves a loss of two.

[Protocol](PROTOCOL.md) · [Roster](../tt2431_cl1558_roster/allocation.json) · [Assignment](../../scripts/continual/crossing_games_deck.py) · [Player and public replay](../../scripts/continual/crossing_games.py) · [Scoring](../../scripts/continual/crossing_games_score.py) · [Results](results.json) · [Tests](../../tests/test_crossing_games.py)

## Active outcomes

Use the same CL488 rolling optical feedback and an initially empty gain fit per role, carried through all starts. The historical cue, direction memory, motor and recovery remain assisted. The experimental arm adds the [CL1552](../cl1552_crossing_edit/README.md) model-based correction in simulation, including forward projections at the decision. Both players receive only public input. No change to standard players. The experimental procedure is outside the intended direct deployment path.

| Start ID | Unchanged | With correction | First different action |
|---|---:|---:|---|
| 11867 | 2 | 2 | Second stroke, read 9, both legal |
| 5203 | 8 | 7 | Eighth stroke, read 4, original only legal |
| 11938 | 3 | 2 | Second stroke, read 26, both legal |
| 5992 | 3 | 4 | Fourth stroke, read 28, correction only legal |
| 11059 | 2 | 2 | Identical |
| 13385 | 4 | 4 | Fifth stroke, read 4, both faulted |
| 2984 | 0 | 0 | First stroke, read 4, both faulted |
| 3254 | 2 | 2 | Third stroke, read 18, both faulted |

Original [games](unchanged/live-0.json.gz) and [proofs](unchanged/replay-0.json), corrected [games](toward/live-1.json.gz) and [proofs](toward/replay-1.json). Independent native replay reproduced events, placements, counts and every measured joint read. The public witness regenerated every action and gain history. The measured feed allocator used 2,952 source manifests. All 24 reserved launch and continuation fingerprints were distinct. Both players saw a legal reply to every return, 24 and 23 respectively. No opponent misses, restarts or fallback choices. Seventeen and sixteen replies changed multiple dimensions under CL349. Streaks reaching three fell from four to three.

Each comparison starts at identical observations through the first differing command. Four starts changed directly through the new pulse. Three first changed at read four because prior experience had affected the rolling gain, before the pulse was computed. [CL1559](../cl1559_crossing_cause/README.md) isolates this effect. Corrected contacts on follow-ups rose from 19 of 24 to 22 of 23, while legal follow-ups fell from 17 to 16. Later arrivals can differ between players.

## Motion and timing

The decision uses the current reference, latest two encoder readings and existing motor plan, after the possible read-four optical revision. On 10 of 31 opportunities a predicted distance above 76 mm triggered a correction. All 31 had a forecast crossing. Original recovery could interrupt motion. The pulse is timed relative to forecast arrival, so contact can occur before it ends.

Sum absolute changes in command, measured velocity and measured joint position across all five axes. For the seven first differences, compare the read before the change through 20 reads after, 147 intervals per role. Per 100 intervals, command variation increased 21.42 to 25.67, velocity variation 76.88 to 97.25 rad/s and travel 9.06 to 9.25 rad. Whole-game rates were 11.08 to 11.53, 58.69 to 61.09 and 4.98 to 4.91 respectively.

On the ten edited reads median controller cost was 7.77 ms, maximum 34.96. One exceeded 16.67 ms. With camera processing, median was 24.24 ms and six exceeded that deadline. Simulation advanced on its original clock. This is a small development comparison only. It cannot establish an online learning advantage, real-time performance or table qualification.

## Reproduce

Use the archived roster and recordings for scoring. For regeneration use a clean disposable checkout before the new roster exists, with the original public source manifests. The allocator and active writers refuse overwrites. CPU seconds were 28.76 for assignment, 268.17 from the four workers including setup after import and compiler children, and 3.71 for scoring after import. Whole process CPU including imports was 179.58 for the two players and 116.65 for replay.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_games_deck
taskset -c 1,3 .venv/bin/python -m scripts.continual.native_batch crossing_games 0 1
taskset -c 1,3 .venv/bin/python -m scripts.continual.native_batch crossing_games 4 5
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_games_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_crossing_games.py
```
