# CL2110 · A late warning leaves too little reach

**Keep the held high forehand.** A learned pulse rescued six of 13 missed returns on 75 distinct practice flights and preserved all 62 wins. On 26 different [CL2100](../cl2100_rally_random/) carry forehands it tied at 20. It turned one previously stable win into a return sensitive to a 5 mm lateral shift. Three of the four transfer flights flagged high on the face struck the rim and the fourth missed. All four remained losses.

[Plan](PROTOCOL.md) · [Acquisition](ACQUISITION.md) · [Frozen comparison](LOCK.md) · [Direct controller](../../scripts/continual/high_crown110.py) · [Scores](summary.json) · [Checksums](files.sha256)

## Read the approach once and deliver a shared correction

The held [CL2095](../cl2095_rally_continuation/README.md) movement already estimates the trajectory of its own joints from earlier optical body and tracking fits. On the first rising, approaching camera packet at or beyond −1.16 m along the table, estimate the gap along the face and the expected height at the net. In practice the vertical component of the face gap had 27.5 mm mean absolute error from the first cue. The later observation gave 3.5 mm on 74 of 75, with one unavailable estimate. On transfer the error changed from 24.3 to 13.6 mm. All 26 were assessed. The four upper warnings had only 2.1 mm error. Errors use the native closest approach, including the miss, for scoring only.

For an upper offset over 45 mm with radius above 65 mm, apply a shared five-axis rate pulse. For a vertical offset below 20 mm and estimated net height below .96 m apply a second learned direction instead. Scale smoothly with the warning, mirror pan and roll and taper the addition to zero at the estimated contact. Keep the existing rate limits. Never revise from a later packet. The CL2072 pose and flight estimate applies only to the unchanged motion. No motion search, simulator input, identity lookup or backpropagation enters the controller. Camera inputs remain the historical public estimates and the inherited opponent view.

Practice used CL2017 earlier and next, CL2028, CL2063, CL2071, CL2077 and CL2095 carry, with one occurrence of each rounded departure fingerprint for fitting. At each archived high forehand the original preparation and public state were restored. Hold was recomputed on earlier histories where the old movement could be revised. Thresholds followed practice inspection. The [offline teacher](../../scripts/continual/high_crown110_fit.py) tested the zero pulse and 100 other shared directions per warning. It shortlisted twelve by nominal performance and compared them with zero under the six CL2072 shifts. The selection protected all nominal wins, then prioritized all-seven success, total wins and nominal wins. Upper warnings gained two of eight missed shots, low net warnings four of five. The selected readout was frozen before running the CL2100 carry comparison. Existing learning streams remained on in responsive branches. There is no additional online learning in this change.

## Isolated native comparisons

Each cell gives nominal / won on all seven / total checks won. Shift the ball by ±1 mm vertically, ±5 mm laterally or ±2 ms along its flight at the archived cue. Use the nominal commands for all perturbations. These are sensitivity checks on the same arrival. Reversing the sign changes only the acquired increment.

| History | Held | Learned | Reversed |
|---|---:|---:|---:|
| Practice, all 83 | 68 / 52 / 494 | 76 / 57 / 532 | 61 / 47 / 434 |
| Practice, distinct 75 | 62 / 46 / 448 | 68 / 50 / 479 | 55 / 41 / 389 |
| Transfer, distinct 26 | 20 / 14 / 155 | 20 / 13 / 155 | 19 / 13 / 137 |

Five individual shifted wins were lost in distinct practice and one on transfer, despite no nominal losses. The CL2095 subset on its own gained one centered net case, with both upper-edge misses unchanged. All three transfer net warnings were successful without intervention. The only shifted loss and all three net changes came from the same game. The four upper warnings gained one shifted win.

## Responsive continuations

Reissue every original CL2095 and CL2100 carry public command in chronological order with the three inherited memories. At a high forehand, restore the same native physics, opponent, observations and cameras. Compare hold to the learned pulse on that stroke only. Continue the original controller until a second award or the end of the point. Confirm the current legal outcome and contact against the [isolated cut](transfer.json.gz) and verify common public input through the first changed command. A successor is credited only when the learner lands the following shot. These local opportunities overlap and cannot estimate a new median streak.

* On [CL2100 transfer](live-new.json.gz), both arms touched 25 of 26, won 20, received 20 replies, and earned 14 successors. There were no displaced or recovered successors on 16 common primary deliveries or four substitutions. The pulse changed seven first movements. It passed the reply, pressure and sampled clearance checks. It failed the required gain, all-seven retention and gain after best-game omission.
* On the 20 answered deliveries, RMS bounce width rose from .275 to .279 m. Median opponent speed was 5.45 m/s for both and median spin changed from 14.47 to 15.06 rad/s. Approach RMS speed rose from 1.439 to 1.443 rad/s. Measured jerk per speed rose from 212 to 233 s⁻², issued from 144 to 168 s⁻². Neither had rapid repeats of direction changes before contact. The 58,443 physics steps checked across both arms showed no sampled overlap. Minimum sampled clearance was 14.2 mm.
* On [CL2095 development](live-recent.json.gz), current awards changed from 14 to 15, successors stayed at nine and both arms needed two opponent substitutions. All current awards received replies. No sampled overlap in 40,023 checked steps. The one extra award disappears after omitting game zero. Median opponent speed rose from 5.18 to 5.61 m/s and spin fell from 20.80 to 17.92 rad/s. RMS width fell from .289 to .279 m. Measured approach jerk per speed increased from 217 to 246 s⁻², beyond the 10% limit.

## Where the movement stopped helping

[Follow-up question](REACH.md) · [Analysis](../../scripts/continual/high_crown110_reach.py) · [Per-flight records](reach.json)

The four flagged transfer losses had a median 8.3 control intervals left. By the endpoint of the pulse the median additional requested shoulder movement was −100 mrad, from integrating the command difference. The measured change against hold was +2.7 mrad. The vertical ball-to-racket gap shrank by a median 1.4 mm. The shoulder was already driving rapidly. This comparison does not identify a specific actuator limit.

After viewing transfer outcomes, estimate where the incoming path might allow a closer contact. Continue each inbound ball in an isolated model of the same surfaces. Its nearest sample to the original approach was a median 1.4 mm away across 101 distinct flights, maximum 3.1 mm. In the optically fitted arm, give the shoulder its maximum horizontal offset, then add the lengths of all three links regardless of joint limits, face direction or speed. Give the incoming center a further 26 mm along the normal. The remaining displacement in the tangent plane is an optimistic lower bound on the radius required in this model. The fitted body, grip compliance, sampled flight and assumed flat face limit its interpretation.

| Transfer game and reply index | At recorded approach | Best lower bound | How much earlier | Table coordinate |
|---|---:|---:|---:|---:|
| 3, 12 | 70 mm | 0 mm | 213 ms | −0.98 m |
| 7, 6 | 82 mm | 22 mm | 167 ms | −1.12 m |
| 21, 28 | 77 mm | 56 mm | 202 ms | −1.08 m |
| 22, 2 | 85 mm | 53 mm | 196 ms | −1.06 m |

The modeled blade radius is 76 mm. A bound over that value can still allow a glancing edge hit. A lower bound inside the face does not establish a legal stroke. Check whether an earlier movement can deliver the required angle and outgoing speed, especially in the final two cases that still need over 50 mm of radius under optimistic assumptions.

## Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and archived histories. Check the committed evidence from the project root.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl2110_high_crown/files.sha256
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_high_crown110.py
```

Regenerate in a separate copy with this study's generated JSON and compressed JSON files absent. Timings affect hashes. After reproducing the first three stages compare decoded practice scores and rates to the originals before refreshing only generated file hashes in the scratch copy of LOCK.md. Alternatively use the four original practice products unchanged and run from transfer onward.

```sh
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_cases
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_fit
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_probe practice
# In a scratch regeneration only, after checking that original and regenerated practice agree.
sed -i '/^[0-9a-f]\{64\}  artifacts\/cl2110_high_crown\/.*json/d' artifacts/cl2110_high_crown/LOCK.md
sed -i '$d' artifacts/cl2110_high_crown/LOCK.md
sha256sum artifacts/cl2110_high_crown/{stroke.json,practice.json.gz,matched.json.gz,training.json.gz} >> artifacts/cl2110_high_crown/LOCK.md
echo '```' >> artifacts/cl2110_high_crown/LOCK.md
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_probe transfer
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_live new
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_reach
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_live recent
taskset -c 0 .venv/bin/python -m scripts.continual.high_crown110_score
```

Retained runs used 931.88 process seconds excluding exploratory checks, compilation subprocesses and tests. Both responsive processes emitted EGL renderer cleanup warnings after saving the verified output and exited successfully. Sampled clearance gives no guarantee between samples or on hardware. This was a replay study only, with no new launches, complete candidate games or change to the standard player.
