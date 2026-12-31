# CL2054 · The learned opening recovered much of the passive rebound

**Changing only the first pitch proposal reduced downward absorption.** On 192 simulated earlier-cue releases the ball cleared 67.1 mm over the moving blade with CL2039 and 71.6 mm with the learned first proposal on the signed arm. On Desk this was 70.5 → 74.8 mm. The same drops over a stationary blade cleared 76.5 mm. Subsequent powered pairs gained two under either body assumption. Both gains disappeared after removing one setup. Keep the original comparison motor.

[Protocol](PROTOCOL.md) · [Fit](FIT.md) · [Transfer lock](TRANSFER.md) · [Readout](../../scripts/continual/first_drive54.py) · [Paired scores](summary.json) · [Tests](../../tests/test_first_drive54.py)

## Direct acquisition

Take four offers in each of 192 [CL2043](../cl2043_response_smooth/README.md) practice setups. Identify the stationary prefix through the first accepted CL1965 paired cue. A separate simulated free-drop condition also admits the earlier public side descent candidate. This is an approximation of earlier engagement. It does not implement or validate the image cue in [CL2046](../cl2046_sight_play/README.md). Neither cue can authorize physical action.

For each prefix evaluate all 27 combinations of −4, 0 or +4 pitch counts and the original [CL2039](../cl2039_response_rate/README.md) unconditional proposal. Use identical releases and camera draws within each comparison. Continue with CL2039 public rate feedback and [CL2050](../cl2050_response_expiry/README.md) empirical projection. Changed issues receive no credit for the denied steering contribution. These 86,016 offline trajectories include waits and repeated launches under two cues and two body hypotheses.

Compare +4 with −4 on each axis holding the other two equal. Regress the average objective difference on public optical position, approach, drift and timing, previous CL1992 estimates and original proposal. A bounded continuous projection emits three direct rates on the first enabled decision only. The same observations still establish subsequent feedback. There is no trajectory search, hidden contact state or clock in the actor. Compare a constant learned from the same experiences and a readout fitted after rotating the training targets. Frozen holds the learned motor and within-attempt feedback while withholding updates between attempts.

In the [fast screen](screen.json), over 256 earlier-cue offers on each body, mean first blade speed improved −39.7 → −3.6 mm/s and simultaneous clearance rose 72.6 → 77.9 mm. Subsequent pairs rose 85 → 88 and triples fell 19 → 15. A diagnostic objective omitting first-flight rewards had 94 pairs and 21 triples but lower first clearance, 74.6 mm. Only the locked primary model progressed.

## First encounter in fresh responsive simulations

The two arm assumptions use the same 24 new installations, eight drops each with independent remounts and restoration as [CL2031](../cl2031_pitch_field/README.md). Signed changes the correlation and magnitude of positive step responses. Desk retains the earlier directional transient and settling. The paired cue activated 181 times. Adding the side cue activated all 192, 78 earlier on shared offers and 11 additional. There was one late start under each gate. Every distinct trajectory, 1,869 per arm, was reissued to verify all dense states.

| Earlier cue, original → learned | Signed | Desk |
|---|---|---|
| First blade lift, mm/s | −50.6 → −13.0 | −31.3 → .6 |
| First absolute rise, mm | 67.3 → 73.5 | 70.7 → 76.3 |
| First simultaneous clearance, mm | 67.1 → 71.6 | 70.5 → 74.8 |
| Blade speed above +1 mm/s | 1 → 66 | 2 → 86 |
| Blade speed above +50 mm/s | 0 → 3 | 0 → 3 |
| Also both heights at least 45 mm | 0 → 2 | 0 → 2 |
| Measured movement before first contact | 145 → 99 | 61 → 60 |

On the signed body 68 first flights gained at least 5 mm simultaneous clearance and none lost that much. Desk had 67 gains and zero such losses. In an exploratory [stationary comparison](passive.json) the same 192 passive trajectories matched exactly across bodies. No active earlier-cue first encounter beat both passive rise and separation by 5 mm with blade lift above 50 mm/s. On signed the count losing at least 5 mm clearance vs passive fell 121 → 60. On Desk it fell 87 → 21.

## Consecutive powered play

Require upward blade speed over 50 mm/s and simultaneous ball rise and signed separation from the moving face at 45 mm, beginning with the **second** encounter and ending at the first failure or expiry. Entries give opening / pair / triple / four over all 192 offers per body. Last columns count pairs at 50 mm. Nobody reached eight.

| Cue and motor | Signed | Desk | Signed 50 | Desk 50 |
|---|---|---|---:|---:|
| Paired, original | 94 / 49 / 20 / 3 | 102 / 50 / 18 / 4 | 43 | 45 |
| Paired, learned | 97 / 49 / 17 / 3 | 101 / 52 / 21 / 7 | 47 | 49 |
| Earlier, original | 96 / 48 / 19 / 2 | 106 / 51 / 15 / 3 | 38 | 45 |
| Earlier, learned | 103 / 50 / 17 / 3 | 109 / 53 / 22 / 7 | 47 | 50 |
| Earlier, constant | 100 / 48 / 16 / 5 | 105 / 48 / 17 / 2 | 43 | 47 |
| Earlier, rotated | 103 / 48 / 16 / 3 | 105 / 50 / 17 / 1 | 44 | 44 |
| Earlier, frozen | 101 / 50 / 20 / 2 | 104 / 45 / 15 / 4 | 47 | 42 |

* Under the earlier cue, five signed pairs were gained and three displaced. Desk had three gains and one loss. Deleting the best room left zero net gain on each. The learned readout beat both conditioning controls on both bodies. Online updates tied frozen on signed. Desk gained eight pairs and displaced none, leaving +4 after deletion.
* On first offers signed pairs stayed at seven, Desk at six. Later pairs went 41 → 43 and 45 → 47. On the 78 actually advanced starts, signed pairs went 19 → 21 and Desk 21 → 22. On B views they changed 13 → 12 and 12 → 13. On restored A they changed 10 → 11 and 13 → 13. The slower half by simulated two-read positive response stayed at 16 signed pairs, the faster half gained two to 34 but lost three triples. Weak contacts gave four extra signed openings and no pairs. These body labels are evaluator only.
* Example signed setup zero, first offer, read four. Pitch offsets [−4, 4, 4] became [−2, −3, −1]. Rounded feedback at read six changed [0, 1, 1] → [0, −1, 1]. All 192 earlier-cue releases had changed rounded feedback before the original second encounter. Mean second encounter time went 425 → 431 ms signed and 431 → 436 ms Desk. Mean simultaneous height went 47.0 → 50.2 and 52.1 → 55.6 mm.
* Rapid turns/s went 4.97 → 4.96 signed and 7.67 → 7.63 Desk. Matched first-15 windows within 10% measured speed gave 8.71 → 7.85 over 104 and 10.08 → 9.70 over 125 respectively. Signed jerk per speed rose 388 → 421 per second squared. Desk held travel over 500 ms rose 10.93 → 11.75 counts. Both exceed their 5% allowances.

[Support check](support.json) stops at the original first command in CL2046 simulated paired MJPG histories. On each optical gate all 58 active initial commands changed. Only the 12 first offers on each gate have the same earlier history. Later proposals are conditional examples only. Two paired and five earlier learned cues fell outside the individual practice ranges of at least one acting optical measurement. The transfer rule did not warrant new rendering. No raw-image outcome, deployment, safety or physical claim follows.

[Summary](summary.json) lists total powers and counts reaching 1, 2, 3, 4 and 8. Combined includes signed separation, power uses absolute rise, combined50 and strict tighten each. Motion vectors hold RMS speed, RMS jerk, jerk per speed and rapid turns/s. The ascent vector gives first lift, rise, simultaneous clearance, offset and contact time in mm/s, mm and ms.

## Reproduction

Use the repository root with CL2046 and CL2050 dependencies. Existing files are verified. In a separate copy with generated results absent append `--record` to the research commands except the practice pilot.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for sample in pilot practice screen
do
  taskset -c 2 .venv/bin/python -m scripts.continual.first_drive54_cues "$sample"
done
taskset -c 2 .venv/bin/python -m scripts.continual.first_drive54_practice
for module in fit screen live support report passive
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.first_drive54_$module"
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_first_drive54.py
sha256sum -c artifacts/cl2054_first_drive/files.sha256
```

Fourteen tests passed. Cue generation, pilot, fit, screen, paired simulations and reissue, support and passive check took 302.102 parent-process CPU seconds, excluding compiler subprocesses, report, tests and inspection.
