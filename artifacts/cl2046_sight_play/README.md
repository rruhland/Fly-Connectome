# CL2046 · Earlier visible movement did not improve repeated bouncing

**Keep the current comparison motor and leave activation unchanged.** In these 60 simulated free drops, the earlier optical estimate increased measurable motion before the first contact from 22 to 37. Both estimates produced six powered pairs and zero triples with the moving-face requirement. The earlier estimate cost one opening and increased held travel by 6%. Using this visual estimate for physical authorization would be unsafe.

| Estimate and history | Active / late | Moved before contact | Opening / pair / triple | Pairs at 50 mm | Conventional pairs |
|---|---:|---:|---:|---:|---:|
| Paired | 58 / 0 | 22 | 29 / 6 / 0 | 4 | 16 |
| Learned | 58 / 2 | 37 | 28 / 6 / 0 | 4 | 13 |
| Frozen | 58 / 2 | 37 | 28 / 5 / 0 | 4 | 13 |

All rows are out of 60, with two waits per role. A late activation is included among the active. Movement means the measured displacement of any pitch joint reached at least half an encoder count strictly before the first contact. The median stricter streak remained zero in every row. For context only, CL2037's stock memory and initial angle estimate earned 27 openings and two pairs here. Several components differ from that historical experiment.

## Where the lead went

* The optical cue and first nonzero issued command coincided in every activation. Median lead among activations went from 35.8 to 59.2 ms. Median lead at the first measurable movement went from −4.2 to +9.2 ms. There were 17 gains and two losses against Paired. The gain remained +11 after removing the strongest installation. Using each offer's first contact against a stationary arm as a common deadline gave the same timing counts.
* Both activated on 57 offers. Learned started earlier on 23, at the same time on 32 and later on two. Each had one activation the other missed. Both missed one. Of the 23 earlier starts, measured motion arrived in time on 19 versus three, yet each produced seven openings. Pairs fell from two to one. In ten with identical earlier memory, the earlier starts had nine timely movements versus three, four openings in both roles, and zero pairs versus one.
* In a [supplementary simulation](DIAGNOSIS.md) of those 23 offers, the mean first impact speed of the paddle changed from −20 to −52 mm/s. This downward motion reduced the first ball rise from 64.9 to 60.0 mm. The next contact arrived at 418 ms instead of 427 ms. Blade speed there increased from 219 to 238 mm/s but mean simultaneous height fell from 38.0 to 36.9 mm. The blade climbed another 19.1 mm on average by the ball's peak. Across **all** 60 Learned offers, 18 openings failed for lack of simultaneous clearance despite sufficient speed and rise. Of the 28 successful openings, six had no third encounter before expiry, two had inadequate speed, seven insufficient rise and seven insufficient clearance. Six earned pairs.
* In the first installation's first offer, both saw the same packets through read four. At that read Learned issued pitch references [−4, 4, 4] counts and Paired remained at zero. Rounded pitch first differed at read five. The image packet first differed at read six. After the second contact the ball rose 51.4 mm under Learned, yet the simultaneous margin was just 29.8 mm. Faster activation alone does not teach the arm to restore separation.
* Learned gained two pairs and displaced two versus Paired. The changes were two pairs each on the nominal arm, three to two on the faster opening arm and one to two on the slower one. Weak and dissipative groups produced zero openings under all three roles. The 12 angled offers had two pairs in each role. On the 12 remounted offers pairs fell from two to one. After restoring A each achieved two on 24.
* Comparing Learned with Frozen isolates ordinary updates. Each had one pair in the first 12 offers, then five versus four on the 48 later ones. Two pairs gained and one displaced leave no gain after dropping the strongest setting. Across all offers the update changed 45 command histories and 44 rounded movements before Frozen's second contact. This establishes influence on motion. A reliable online gain remains unproven.

| Motion mean | Rapid turns/s | Jerk per speed | Held travel, counts |
|---|---:|---:|---:|
| Paired | 4.10 | 414 | 9.14 |
| Learned | 3.92 | 393 | 9.68 |
| Frozen | 4.07 | 389 | 11.70 |

On 51 matched first-15-read movement windows within 10% speed, Paired and Learned gave 7.73 and 7.57 rapid turns/s. Full runs include waiting and holds. These are movement proxies. The next motor experiment should account for the descending first impact and the movement of the face during the following flight.

## How it was tested

[Protocol](PROTOCOL.md) · [Free-drop simulation](../../scripts/continual/sight_play46.py) · [Public reissue and score](../../scripts/continual/sight_play46_report.py) · [Results](summary.json) · [Decision record](decision.csv)

Use the [CL2039](../cl2039_response_rate/README.md) unconditional signed-response motor and [CL2037](../cl2037_desk_transfer/README.md) apparatus in 12 simulated installations of five free drops each. Three assumed time courses of the signed Desk actuator fit cross four ball laws. The two 640 × 480 MJPG cameras include exposure integration, detector clocks and wrist rotation. Every new drop begins from stationary Ready. One drop per installation has an oblique grip. On the third exposure sequence the cameras move to configuration B. They return to A for the last two. The synthetic hand colors cycle by offer index, so the moved camera is confounded with a particular color. These are reused development conditions. Earlier CL2041 evaluation included the first drop of each installation.

* **Paired** uses the CL1965 paired descent estimate. **Learned** uses the earlier eligible CL2041 readout. Each applies the same CL1992 update to its own previous completed public history. The readouts, optical and motor, stay fixed. No tilt calibration is supplied to the motor. Empty images go only to perception.
* **Frozen** uses the learned estimate, keeping the original memory across drops. Within each attempt the same feedback and receipt rules apply. For the first offer of every installation its commands and trajectory match Learned. No simulator state or score enters the acting estimate. No planning, release timer, backpropagation or hand-coded joint sequence.
* Grade all 60 offers per role, including waits and late starts. The initial encounter never earns credit. Require consecutive upward hits from contact two above 50 mm/s and at least 45 mm each of ball rise and signed clearance from the moving face at the same sample before loss or expiry. The 50 mm sensitivity tightens both. Conventional scoring uses only the upward speed and rise. Jerk per speed has units of inverse seconds squared. Rapid sign reversals are counted per second. Held travel measures the path in counts during 500 ms from the end of control.

**No movement permission follows.** The [CL2041 support check](../cl2041_release_sight/README.md) found signals on visible contacts under color and pose changes, and even on suspensions indistinguishable in both cameras from free motion. This experiment includes only simulated free drops. CL1965 and CL1733 document the missing registered image histories in public Desk 65 evidence. No hardware, real camera, launcher or private recordings were used.

Every waiting comparison matched the earlier CL2037 public observations through the first differing start, with first-offer hashes matching CL2041 through activation or all available passive packets. We checked identical feedback, exposures and optical features through the first differing command on each offer. There were 43 changed command histories against Paired and 36 with rounded changes before Paired's second impact. Reissuing from public marks and saved optical descriptors reproduced 10,800 decisions across the three roles. Dense simulation replay checked every one of the 167 distinct trajectories and the held continuation. Recording, reissue and supplemental analysis used 467.65 CPU seconds, excluding compilation, tests and inspection.

## Reproduce and inspect

Use the CL2037 environment at the repository root, retaining CL2039, CL2041 and earlier dependencies. For a fresh recording in a separate copy, leave only the Markdown and shell files in this study's artifact directory and omit `--check`. Recording skips complete rooms matched to [inputs](inputs.sha256). CPU timings vary. [Tests](../../tests/test_sight_play46.py) also re-render a complete offer and check for tampered feedback, image hashes, timing and commands.

```sh
bash artifacts/cl2046_sight_play/reproduce.sh --check
```

The compressed room archives store image hashes, public descriptors and detections, inputs, issued references, readings, and complete before/after memory records. The summary lists total returns followed by numbers reaching one, two, three, four and eight. The movement vectors list speed, jerk, jerk per speed and rapid reversals. Common second encounters list face speed in mm/s, time in ms and common rise and clearance in mm. Comparisons order Learned first and the listed reference second. The [contact audit](mechanism.json) has the per-offer failure stage.
