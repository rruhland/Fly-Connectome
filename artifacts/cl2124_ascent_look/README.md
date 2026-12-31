# CL2124 · Earlier wrist adjustment ties on transfer

**Keep the held high forehand.** Acting four reads after the first rising packet saved five of fourteen flagged misses in practice with no nominal losses. Among 32 distinct archived comparison flights the detector fired only three times. It kept both flagged wins and left the miss unresolved. All 224 comparison checks were unchanged.

[Protocol](PROTOCOL.md) · [Acquisition](SELECTION.md) · [Transfer lock](LOCK.md) · [Movement](../../scripts/continual/ascent_look124_live.py) · [Scores](summary.json) · [Checksums](files.sha256)

## What the player learned

An earlier [committed forehand](../cl2113_high_drive/README.md) improved on practice flights and lost four wins elsewhere. A change of ±1 mm in the incoming height was enough to vary the crossing height by a median of 75 mm. Keep a single shared preparation through the first positive vertical velocity in the public tracker. Wait four more 60 Hz observations. Estimate the incoming flight with CL2068 and the contact on the original, unchanged motion with CL2076. Require a forecast crossing height between 1.08 and 1.55 m, more than 45 mm upward and 65 mm radial displacement along the face, with at least seven controller reads left to meeting.

Use one acquired ten-component output across both sides and all warnings. It specifies five joint-rate changes during approach and five at the estimated meeting. Both pulse shapes ease in. The terminal one eases out over six reads unless ordinary recovery takes over first. Preserve the original direct rate clip. In [offline simulation practice](pilot.json.gz) compare the unmodified tape to 72 signed changes. Prefer preserving every current win, then higher legal count, then smaller movement. Only one changed candidate kept every nominal practice win. It reduced the fourth rate by up to .24 near arrival. Hidden state, identity, simulated rollouts and outcome labels do not enter the deployed decision. There is no backpropagation or additional online learning. Inherited ordinary learning remains active in the responsive branches.

## Matched native approaches

Use the same archived prefix and every distinct CL2113 arrival for practice. Use the CL2072 rounded opponent departure to exclude repeats across and within sets. Of 76 comparison arrivals, 32 remained. Reconstruct hold on older histories. These comparisons use distinct incoming flights in familiar archives. They cannot establish a median change on new games.

Each cell gives **legal / legal on all seven / total successful checks**. Six shift checks hold commands fixed at nominal while modifying the incoming ball by ±1 mm vertically, ±5 mm laterally or ±2 ms along its path. Delayed uses the same early warning but defers the same peak adjustment to the CL2110 late optical threshold. Only 16 of 25 practice alerts and two of three transfer alerts still had at least seven reads left. Reverse changes the sign at the early warning.

| Comparison | Flights | Held | Acquired | Delayed | Reverse |
|---|---:|---:|---:|---:|---:|
| Practice | 136 | 112 / 76 / 805 | 117 / 77 / 820 | 114 / 75 / 808 | 102 / 69 / 748 |
| Practice alerts | 25 | 11 / 7 / 115 | 16 / 8 / 130 | 13 / 6 / 118 | 1 / 0 / 58 |
| Transfer | 32 | 30 / 19 / 198 | 30 / 19 / 198 | 30 / 19 / 198 | 29 / 18 / 192 |
| Transfer alerts | 3 | 2 / 1 / 16 | 2 / 1 / 16 | 2 / 1 / 16 | 1 / 0 / 10 |

All five new practice wins came from distinct games. The movement gained sixteen checks and lost one shifted win. Matched common-window measured jerk per speed changed from 193 to 190 s⁻² on practice alerts and 169 to 165 on transfer alerts. Median legal launch speed rose from 4.38 to 4.42 m/s and from 4.35 to 4.48 m/s respectively. No negative samples among 16,248 480 Hz approach clearance states across both arms, minimum 14.2 mm.

## How the wrist changed contact

Among the 25 practice alerts the median requested change in wrist bend by the last shared pre-contact sample was −136 mrad. The measured change was −68 mrad. Median improvement in the vertical component of displacement across the face was 5.1 mm, in the radius 2.3 mm. Seven of the fourteen initial misses remained unsolved by every one of the 73 candidates. This constrains this movement family only.

The three transfer alerts had a median of 14.6 reads left. The wrist moved −113 mrad against −143 mrad requested. This closed the vertical gap by a median of 8.5 mm, while moving the ball toward the lateral edge on all three. Median radial improvement was just .7 mm.

| Transfer cue, game and leg | Vertical gap, mm | Absolute horizontal gap, mm | Face radius, mm | Current award |
|---|---:|---:|---:|---|
| CL2100 reference 14, 3 | 103.7 → 98.2 | 38.3 → 51.0 | 111.8 → 110.8 | Miss both |
| CL2100 reference 17, 2 | 56.1 → 47.6 | 20.6 → 35.6 | 60.1 → 59.4 | Win both |
| CL2077 reference 16, 6 | 59.0 → 44.3 | 30.9 → 49.3 | 67.0 → 66.7 | Win both |

The missed ball remained outside a 76 mm blade radius. It is worth training coordinated hand position and angle from many nearby arrivals with regenerated causal optical evidence. A larger wrist correction alone would have to overcome both the 35 mm remaining radial excess and the observed sideways shift.

## Response to the next delivery

[Plan after the isolated tie](REPLY.md) · [Replay](../../scripts/continual/ascent_look124_reply.py) · [Reference evidence](reply-random_ref.json.gz)

At the two compatible CL2100 reference alerts, restore the ordinary player's exact public and learning history, both physical arms, opponent and camera at the high cue. Change only this stroke. Count paid legal returns before the point ends or the learner's next legal award. Run the same comparison after moving the incoming ball 1 mm down or up immediately after the initial common camera packet. Continue through the real public tracker in all six branches. The altered height is hidden from the player.

* On CL2100 reference game 14, both missed the nominal shot. Both shifted balls suppressed the warning and yielded two awards under each controller.
* On reference game 17, both earned the first award. Only the wrist adjustment earned a second. The opponent switched from the primary request to substitute index 2 in that branch. This fails the substitution screen. Lowering the ball gave zero and raising it gave one award per controller. The wrist adjustment fired only on the lower shift.
* On the selected CL2100 carry practice rescue in game 3, the movement changed zero awards to one. Both shifted balls suppressed the adjustment, yielding two awards on the low shift and one on the high shift with either controller.
* On the selected CL2095 carry practice rescue in game 10, the movement changed zero awards to two. Both shifted balls suppressed the adjustment and yielded one award per controller.

Across eight shifted opportunities, seven suppressed the adjustment. Every actual camera decision earned the same current grade as the static shifted movement. The four local opportunities include two training rescues selected on success. They do not support inference about unselected strokes or whole-match streaks. There was no sampled overlap in 25,671 physics steps, minimum 14.2 mm. No hardware inference.

The first reference replay stopped at a check expecting no unsupported optical projection across the entire archive. The recorded reference controller already reported one in game 23, outside either changed game. Rerunning with an exact per-game comparison to the archived unsupported observations verified that the new branches introduced none.

## Reproduction

Use the CL1725 environment and retained historical cuts. From the repository root check all dependencies and the public controller.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl2124_ascent_look/files.sha256
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ascent_look124.py
```

Regenerate in a separate copy with the generated CL2124 JSON and compressed JSON absent. Timings are included in hashes. Compare decoded practice results and movement first and refresh only the regenerated file hashes in the scratch lock. Optionally use original frozen products and begin at the transfer cases.

```sh
set -e
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_pilot
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_check practice
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_score practice

# Refresh timing-dependent hashes in a scratch regeneration only
target=artifacts/cl2124_ascent_look
sed -i '/^[0-9a-f]\{64\}  artifacts\/cl2124_ascent_look\/.*json/d' "$target/LOCK.md"
sed -i '$d' "$target/LOCK.md"
sha256sum "$target"/movement.json "$target"/{pilot,practice}.json.gz >> "$target/LOCK.md"
echo '```' >> "$target/LOCK.md"
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_cases
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_check transfer
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_score transfer
for panel in random_ref new recent
do
    taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_reply "$panel"
done
taskset -c 0 .venv/bin/python -m scripts.continual.ascent_look124_report
```

Retained runs used 312.32 process seconds excluding compilation subprocesses, exploratory checks, a repeated setup and tests. The three responsive replay processes emitted ignored EGL cleanup warnings after saving verified output and exited successfully. No new games, protected launches, live controls or software settings changed.
