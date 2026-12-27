# CL1897 · A small opening change and the rest of the rally

**Keep the existing player.** Adding one encoder count to the opening pan movement gained seven legal returns on six complete native starts. Omit the largest change and it lost one. Removing a count lost five. Neither change saved a single opening or next return. Two of the six starts spanned three or more legal returns across the three conditions, below the prespecified three-start threshold for broad sensitivity.

[Protocol](PROTOCOL.md) · [Historical comparison](panel.json) · [Complete games](games.json.gz) · [Scores and audits](results.json) · [Checksums](files.sha256)

![Opening change, legal returns and following bounce displacement on each matched start](games.svg)

## Is a different known player enough?

Reconstruct all 24 historical launches of [CL1790](../cl1790_fresh_effort/README.md) original and fixed early preparation, [CL1819](../cl1819_rally_advance/README.md) carry, frozen and raw velocity revision, and [CL1829](../cl1829_reply_effect/README.md) gradual revision. There were nine starts with just one command path across all six players, three with two, two with four and ten with six. Exact duplicate movements also matched every observation, placement and event. On the nine shared trajectories, six endings missed the ball entirely and three touched without a legal return.

Even granting a selector hindsight to choose the longest complete trajectory per launch among all six, the total would be 222, median 7.5 and maximum 29. This is a limit on choosing among the **recorded whole games**, each with its own prior learning. It does not limit a new within-game controller. These are the same 24 starts throughout.

## One controlled difference

On the first six consecutive CL1790 launches use the fixed early player, with its 159 examples for timing, public assisted camera, previous CL908 five-joint demonstrations and ongoing optical calibration. Replay earlier zero-condition games in order to restore the same pre-launch state for every fork. Apply an additive diagnostic change to the first six pan increments after the first cue. Each change is one sixth of a count in either direction, preserving command bounds. Continuous native actions, 4,096 counts per revolution. Then leave the entire approach, reaction and recovery to the same learned player. Both directions used the original native physics, reactive TT2260 opponent and their own subsequent observations. No changes to tracking, setup, hardware or safety. No search or backpropagation in play.

| Pan change | Legal returns by start, zero-based | Total | Ended with contact | Measured RMS speed | Measured rapid turns/s | Jerk per speed |
|---|---|---:|---:|---:|---:|---:|
| Zero | 2, 2, 7, 5, 3, 5 | 24 | 2 | .985 | 3.23 | 1054 |
| −1 | 4, 2, 1, 3, 2, 7 | 19 | 3 | .995 | 3.04 | 1004 |
| +1 | 2, 4, 7, 3, 2, 13 | 31 | 1 | 1.107 | 3.43 | 953 |

Negative gained four and displaced nine, positive gained ten and displaced three. All 12 changed openings retained the original award. The shared incoming contact and bounce matched through the first decision. Peak pan reference difference before opening contact was one count on every change. Peak measured differences spanned 1.03 to 1.34 counts. On identical requested next targets, horizontal bounce displacement ranged from 2 to 356 mm, median 47 mm. The next return was lost once, on start two after −1, with a 301 mm displacement. This start originally had one command path across the six historical players. Its loss alone cost six returns. The largest gain came on start five after +1 and a 356 mm displacement. All other changes of score arose after two legal returns.

The CL1777 motion measures cover whole games at 60 Hz over five axes. Speed is in rad/s and jerk per speed in inverse seconds squared. A rapid turn repeats a reversal within three reads, both steps above .001 in magnitude. No rapid issued turns. Movement comparisons include different lengths and arrivals. All 9,948 commands reissued from public histories, including 3,314 original. No opponent misses or fallback placements. Serves add zero, opponent misses would preserve the streak and every game ends at an arm fault. Two changed starts ended in fixture contact, positive on one and negative on five. This is a simulation diagnostic only.

## What did new optical learning contribute?

[Learning plan](LEARNING.md) · [Selected follow-up](FREEZE.md) · [Frozen trajectories](frozen.json.gz)

Suppressing within-game gain updates while retaining the original pre-launch calibration and available observations reproduced 12 of the 18 complete command paths. On starts one and four every condition matched. No frozen branch differed by the second contact or end of a missed second shot. The six disagreements first changed commands on offers three to eight. The negative six-return change on start two occurred with both compared trajectories exactly reproducible without within-game updates.

On start five, selected after seeing the +8 gain, replay the three frozen branches to termination on the active court. Zero, plus and minus earned 7, 13 and 6 respectively, against 5, 13 and 7 when updating. All 3,162 frozen commands reissued, no fallback placements, zero ended in fixture contact. **The +8 change became +6 without new calibration.** Freezing changed the movements even on the tied 13. This is one deliberately selected case. No independent physical witness for the new games or claim of learning from the perturbation.

The matched result supports checking a new movement on the shared incoming ball and following it through the next two returns before giving later streak differences full credit. Prioritize a new family of approaches that can actually differ before the six common missed contacts. Compare against signed one-count disturbances on the same prefixes, preserve previous wins, and separately test the benefit of carrying the acquired response across launches.

## Reproduction

Use revision `6ac9bcf93` with these files. Verify from the repository root. For regeneration use a disposable copy containing the three plans and README only in the new artifact directory. CPU-dependent stop conditions and timings can change records and hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1897_rally_sensitivity/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_sensitivity.py

# Regeneration only, in the disposable copy
for stage in native panel score chart freeze
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_sensitivity_${stage}"
done
```

Nine tests passed. Recorded 246.60 CPU seconds from shell timings including child processes. Native games 163.57, historical panel 2.68, scoring 8.46, chart .16, selected freeze 68.93 and two test invocations 2.80. Excludes short inspections and checksums. Usage unknown.
