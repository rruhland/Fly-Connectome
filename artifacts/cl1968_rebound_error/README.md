# CL1968 · Updating direct pitch rates from a visible rebound

**The update helped across the full mix of simulated setups and missed the main Desk target.** On 624 releases from rest, 957 powered returns vs 852 from resetting each time, with 119 vs 104 triples. Faster arms contributed most of the gain. On the 312 releases using historical Desk response fits, powered openings improved from 226 to 246, but triples fell from 44 to 37. Four triples gained in four different sessions and eleven lost. The [predeclared gate](COMPARE.md) failed. Keep the result as a research comparison. There is no evidence here of readiness for an arm, wrist-only transfer, acquiring a new skill, or retaining earlier table play.

[Protocol](PROTOCOL.md) · [Comparison](COMPARE.md) · [Motion check](MOTION.md) · [Response learner](../../scripts/continual/rebound_error.py) · [Complete analysis](report.json) · [Motion and limits](motion.json)

## Six releases on each of 104 new setups

![Changes by session](histories.svg)

The [steady panel](steady.json.gz) uses paired optical evidence. All 624 registered the blade. There were 598 activations, two late, 26 waits, and 593 usable traces with the primary. A second visible rise was observed on 567. Median active lead was 57 ms. Median run one, longest six, no eights or powered initial contacts. The table gives counts of releases reaching each run length at 45 mm. The final column counts total returns at 50 mm.

| Feedback controlling the next attempt | Openings | Pairs | Triples | Fours | Returns | 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Retain measured error and timing | 503 | 251 | 119 | 56 | 957 | 896 |
| Reset to broad | 464 | 235 | 104 | 38 | 852 | 773 |
| Equal-practice fixed | 469 | 221 | 111 | 34 | 847 | 785 |
| Fixed quick | 384 | 180 | 65 | 22 | 656 | 611 |
| Fixed Desk | 433 | 154 | 6 | 0 | 593 | 512 |
| Equal-practice timing only | 495 | 252 | 123 | 41 | 916 | 845 |
| CL1963 most recent role choice | 493 | 244 | 97 | 42 | 889 | 813 |
| First useful observation only | 503 | 248 | 118 | 50 | 939 | 884 |
| Last useful observation only | 505 | 248 | 112 | 54 | 948 | 883 |
| Remove remembered optical error | 501 | 255 | 116 | 43 | 922 | 842 |
| Remove remembered timing | 468 | 229 | 117 | 40 | 866 | 803 |
| Learned intercept after first evidence | 477 | 238 | 102 | 28 | 849 | 776 |
| Invert optical error | 480 | 228 | 69 | 13 | 791 | 714 |
| Invert timing | 419 | 172 | 79 | 22 | 696 | 643 |
| Invert both | 443 | 177 | 59 | 16 | 698 | 623 |
| Exchange feedback across setups | 460 | 221 | 90 | 26 | 804 | 732 |

Reset was strongest among fixed motors by total returns, both overall and on the fitted subset. Against reset, 41 opening gains and two losses, 31 pair gains and 15 losses, 40 triple gains and 25 losses. The total improved on 48 histories and declined on 20. Dropping the largest gain left +92 returns. A descriptive paired bootstrap of complete histories gave a 95% interval of +45 to +168. At 50 mm, triples improved from 85 to 112. On the 192 shifted-camera offers, returns improved from 224 to 256.

**What the controls establish.** The signed information matters more than the unconditional offset. Of the +105 over resetting, +77 came from quick arms. Adding optical memory gave +35 over its removal (interval −8 to +80) and +41 over separately training without it (−3 to +88). The differences vs retaining only the first or the last usable evidence were +18 (−3 to +41) and +9 (−2 to +21). Stronger evidence for adjusting once than for carrying older measurements. Per-attempt returns were 139, 177, 168, 153, 158, 162 vs reset 139, 157, 147, 135, 134, 140. The initial motor was identical.

**A later visible rise.** A separate [correction](../../scripts/continual/rebound_error_active.py) uses the following optical excursion relative to 50 mm and the imbalance of measured upward pitch progress around the delayed low. It yielded 917 returns and 119 triples. Inverting that update gave 880 / 108, suppressing height 916 / 110, suppressing timing 925 / 122, an equal-practice constant extra change 945 / 121, and inverting both initial and later signals 691 / 59. No improvement over the primary. The first visible rise can primarily reflect an initial passive collision. This study does not establish an advantage from learning specifically from the first **active** strike.

## Separate actuator and contact families

Each row has 78 offers. Entries show openings / pairs / triples / fours. The comparison with separately trained timing alone uses the same exposure as the primary. The four fitted groups reuse response families drawn from earlier Desk fits, including assumptions about unmeasured directions. The additional delay and nonlinear contact are stress cases. The remaining groups use earlier simulated responses or blends.

| Setup | Retain both | Reset | Train with timing only |
|---|---|---|---|
| Fitted, weak ball | 45 / 0 / 0 / 0 | 31 / 0 / 0 / 0 | 42 / 0 / 0 / 0 |
| Fitted, elastic ball | 72 / 48 / 12 / 6 | 72 / 43 / 11 / 9 | 72 / 47 / 15 / 7 |
| Fitted, extra delay | 57 / 13 / 0 / 0 | 51 / 12 / 1 / 0 | 57 / 14 / 4 / 1 |
| Fitted, nonlinear damping | 72 / 51 / 25 / 12 | 72 / 53 / 32 / 14 | 72 / 53 / 24 / 10 |
| Historical, soft ball | 45 / 0 / 0 / 0 | 37 / 0 / 0 / 0 | 40 / 0 / 0 / 0 |
| Historical, ordinary ball | 73 / 40 / 17 / 7 | 72 / 38 / 14 / 5 | 73 / 38 / 15 / 7 |
| Blended response | 66 / 30 / 10 / 3 | 66 / 33 / 9 / 5 | 66 / 30 / 13 / 2 |
| Quick | 73 / 69 / 55 / 28 | 63 / 56 / 37 / 5 | 73 / 70 / 52 / 14 |

The fitted aggregate gave 423 vs 409 returns, 112 vs 108 pairs and 18 vs 23 fours. The advantage remained +10 without the strongest setup but the interval was −13 to +39. At 50 mm, 392 vs 379 returns and 35 vs 42 triples. Suppressing optical memory improved the main fitted result to 427 returns and 40 triples. Keeping only the latest feedback gave 424 and 35. The fixed Desk specialist still gave 49 openings and five pairs on the weak fitted group.

**Correction to the grouping language in the lock.** The nonlinear law in [field_court.cpp](../../scripts/continual/field_court.cpp) replaces the sampled weak restitution with a speed-dependent coefficient, then applies radius-dependent recoil. Measured apparent restitution at initial contact under the primary was .644–.789, median .715, and rose to a median .738 at the next contact. The ordinary weak fitted case had median .579 throughout. The originally grouped Desk plus damped comparison remains in `weak_fitted` in the report (212 vs 208 returns, 25 vs 32 triples). It cannot be interpreted as uniformly weak contact. The seven net lost fitted triples came from the nonlinear group. The elastic plus delayed group had 211 vs 201 returns and 12 vs 12 triples.

## Changes, restoration and replay

[Unannounced changes](change.json.gz) use four offers on A, four on B and four back on A. Six histories per shift type, 24 total. Of 288 starts, 281 activated and 280 had usable primary feedback. No late starts. Counts below include the first attempt in each stage.

| Method | Returns on A / B / A | First of each stage | Total returns | Triples | Fours |
|---|---|---|---:|---:|---:|
| Retain both | 161 / 152 / 155 | 36 / 34 / 29 | 468 | 59 | 33 |
| Reset | 137 / 139 / 130 | 36 / 31 / 35 | 406 | 47 | 16 |
| Equal-practice fixed | 137 / 142 / 140 | 35 / 37 / 30 | 419 | 56 | 12 |
| First evidence only | 162 / 129 / 168 | 36 / 33 / 40 | 459 | 61 | 33 |
| Latest evidence only | 162 / 150 / 162 | 36 / 33 / 31 | 474 | 61 | 37 |
| Timing only, separately trained | 157 / 137 / 154 | 36 / 32 / 29 | 448 | 65 | 25 |
| Invert both | 115 / 113 / 109 | 36 / 36 / 27 | 337 | 22 | 7 |

Across arm, ball, both and rig changes, respectively, 117, 114, 131 and 106 returns vs 102, 112, 118 and 87 for the strongest fixed by total. Descriptive interval for the difference +23 to +78. Repeated feedback helped in B compared with keeping the first estimate. On the first restored offer the primary trailed both reset and the first-only estimate. There was no demonstrated advantage in remembering the original setup.

On the [earlier CL1963 sessions](prior.json.gz), the strict camera observation activated on 222 of 288 with two late. Prior activation, powered return and movement records were reproduced exactly for the three CL1956 roles and the latest CL1963 choice. The primary reached 156 openings, 80 pairs, 44 triples, and 331 returns (311 at 50 mm). Fixed quick reached 129 / 97 / 62 / 334 (323 at 50 mm), CL1963 latest reached 152 / 86 / 56 / 333 and reset 107 / 55 / 32 / 213. The new rule did not beat the strongest fixed motor by total on the reused strict histories.

## Decoded camera check

The [rendered test](images.json.gz) uses six releases each on eight of the steady setups. All 48 registered the blade. Four waits, no late starts and 44 usable primary traces. The proxy activated on the same 44 plus one. These are different observations of matched setups and cannot be pooled.

| Method | Proxy returns | MJPG returns | MJPG openings / pairs / triples / fours | MJPG returns at 50 mm |
|---|---:|---:|---|---:|
| Retain both | 58 | 63 | 38 / 15 / 6 / 4 | 59 |
| Reset | 50 | 53 | 36 / 12 / 4 / 1 | 46 |
| Equal-practice fixed | 62 | 60 | 37 / 12 / 7 / 3 | 56 |
| Remove optical memory | 59 | 57 | 38 / 13 / 5 / 1 | 52 |
| Invert both | 51 | 49 | 34 / 9 / 3 / 3 | 42 |

The three-return difference vs fixed disappeared after removing the strongest setup and its interval was −11 to +14. On the 24 offers with fitted responses, 34 returns and two triples vs fixed 35 and four, reset 32 and two. Both primary fitted triples came from the nonlinear contact setup. No pair on the weak fitted arm.

## When commands changed and what kept moving

Against reset on steady, 492 motions changed. For 256 the first differing target preceded the first physical contact. For 487 it preceded the second contact and in 473 even the rounded measured positions differed before the second contact. The median lag between changed target and changed reading was two reads. The latter led contact two by a median 195 ms on the reset clock. Starting on the same observations, adaptation can change the current rate before the arm has produced a new return.

Full 60-read records across all five axes and all 624 offers, including idle intervals. The first 15-read comparisons match each drop to itself at similar measured speed. Retained travel continues 15 reads from expiry or the horizon, with references held. The mean / max travel below is the sum of Euclidean joint increments in counts. Values are descriptive. No stop or physical smoothness validation.

| Method | Issued / measured RMS speed rad/s | Issued / measured RMS jerk rad/s³ | Issued / measured jerk per speed s⁻² | Issued / measured rapid turns per second | Held travel mean / max |
|---|---|---|---|---|---|
| Retain both | .259 / .192 | 174 / 102 | 648 / 504 | 8.27 / 7.89 | 10.08 / 46.01 |
| Reset | .253 / .183 | 177 / 102 | 672 / 532 | 8.91 / 7.92 | 9.94 / 40.96 |
| Equal-practice fixed | .250 / .186 | 161 / 95 | 619 / 485 | 7.39 / 6.49 | 7.16 / 44.38 |

Over the first 15 active reads at measured speed within 10% of reset, measured jerk per speed was 506 vs 510 s⁻² on 441 offers. Against equal-practice fixed it was 498 vs 486 on 482 offers. Matching each axis individually to reset gave shoulder 583 vs 576 over 369 offers, elbow 483 vs 485 over 430 and wrist 484 vs 497 over 418. The aggregate improvement vs reset concealed a shoulder regression. The final reference reached a bound on 507 offers. Mean final target norm 48.8 counts vs 51.9 reset.

The [independent reissue](../../scripts/continual/rebound_motion.py) reproduced aggregate measured movement and held travel. Among 598 activations, face-center travel after expiry or the horizon was 10.95 mm mean, 45.19 mm max, vs 10.71 / 45.14 reset. Largest joint excursions outside their start-to-end intervals were 6.33 shoulder, 4.09 elbow and 2.48 wrist counts vs 5.45, 4.27 and 2.71. These are sampled at 30 Hz and may miss faster movement. Of the 251 pairs, the next required contact was absent in 89, too slow in 22, too short in 21 and powered in 119.

For the 20 fitted opening gains vs reset, the first return's upward face speed increased by a median 93 mm/s. Separation occurred 10 ms earlier at a median 12.6 mm higher point. All 20 absolute peaks were higher. Only two of the four fitted triple gains had a corresponding third return contact while reset was still active and had reached a pair. Only one of those two peaks was higher. These checks use full-horizon peaks and do not affect the scores.

## What changes after each attempt

Use the [CL1956 broad motor](../cl1956_field_rates/README.md) on the first attempt. Each of the three pitch rates depends on the current optical gap and its secant, issued positions and acknowledged rate, measured positions and increments. It is a 36-coefficient [direct mapping](../../scripts/continual/field_rates.py). Each subsequent command changes the next joint response and both optical observations. No motion precedes the observation of falling. During the simulated movement each pitch remains within ±34 counts, ±8 per read and ±4 change. Pan and roll stay at Ready. Expiry holds the last reference, which need not be near Ready. Every subsequent offer starts at rest, with no attempt to move back to Ready simulated.

The [public update](../../scripts/continual/rebound_error.py) measures an error on a completed drop, without reading the score. Keep up to 20 active pre-write readings and verify the reference against the last receipt. At least nine distinct optical timestamps and a rise and fall must be present. Repeated optical samples can enter the 20 values. Invalid acknowledgments, interruptions and missing evidence do not introduce a zero estimate. Find a minimum among the first seven observed gaps and a maximum in the next seven reads. Subtract 26 mm from that maximum to estimate height above nominal contact, then subtract 44% of the estimated arrival height. Estimate arrival with the first gap, secant, half a read of gravity correction and conservation of energy. Divide by 25 mm and clip to ±1.6. This estimate neglects blade movement. A second visible arc after the initial bounce is assessed separately.

Estimate joint timing from the first 15 enabled readings. Regress measured changes on increments of **acknowledged references**, with four lag windows (0–1, 2–3, 4–5 and 6–8 reads) and a ridge of 12. Take a weighted difference of the earlier and later responses, center and scale, then blend shoulder and wrist at .7 and .3. Keep the first valid optical and joint measurements and add 60% of the difference on subsequent valid measurements. With averaged optical error `e` and timing `l`, the next motor uses

    W(next) = W(broad) + A + B e + C l + D (e × l)

The four learned 36-vectors change the rate feedback, including its sensitivity to optical speed. The same update runs on every setup, with no arm label or switch notice. All changes within a drop still require the ordinary public camera and body loop. This is a learned rule for adapting practiced motor coefficients across drops, with no new skill acquired during evaluation.

## How it was trained

[Practice](../../scripts/continual/rebound_error_sequence.py) uses population search without gradients. The selected final mean started with the broad weights and zero correction. Each of 180 generations drew 32 settings and three independent releases per setting. Reuse the first broad observation for all candidates, then act twice from retained, candidate-specific public measurements. There are 30 proposals plus the current mean, for 362,880 simulated offers including the first observations. The same search and training draws were run for unconditional coefficients and for an encoder-only fit. An earlier two-release search and a later [second-arc correction](../../scripts/continual/rebound_error_active_fit.py) are separate development costs. Practice uses an idealized delayed side sensor with scale, timing and missing-sample variation. Contact and motion information from simulation is available to the training objective and final scorer only. It is absent from both action and memory.

[Paired observations](../../scripts/continual/rebound_error_transfer.py) use the [CL1958](../cl1958_field_session/README.md) proposal and receipt session and the [CL1965](../cl1965_release_optics/README.md) optical measurements. The faster transfer path uses projected camera features with separate phases, the rig fixed during each setup and no fingers. The image path renders obscuring and withdrawing fingers and decodes both simulated MJPG streams. The optical rules accepted some supported descents in earlier work. **Neither rule grants permission to move.** There was no hardware access, launcher change or physical test.

The [evaluator](../../scripts/continual/rebound_error_score.py) reuses identical same-offer weights only. Different weights always face their own responsive motion and optical outcomes. Save and restore each independent history between offers. The deliberately mismatched observation control rotates usable records after the same offer index. No future offers are used. Counting starts at the second physical contact. Require more than 50 mm/s upward local blade speed and at least 45 mm observed rise above separation before expiry, then count consecutive qualifying returns. Regrade the same motions with 50 mm. A first collision alone never scores.

## Reuse and reproduce

For a simulation-only callback, initialize a [Memory](../../scripts/continual/rebound_error.py) with `prior` and `weights` from [carry-196805.npz](carry-196805.npz). Use `memory.weights()` for each new [Session](../../scripts/continual/field_session.py). Pass every actual observation, proposal and receipt in order to a fresh `Trace(normalized=True).observe`. At the end call `memory.update(trace.finish())` once. Restore with the same parameter file and treatment. A memory record contains the running measurements, not the motor file. Do not use this callback to authorize, schedule or transmit physical actions.

The [protocol](PROTOCOL.md) describes development and pilot choices. The simplified pilot's exploratory wrong-sign check inverted the stored estimate at each update. The responsive comparison instead inverts each newly observed signal before blending, preserving previous signed measurements. Practice uses a zero feature vector for absent initial evidence and can still apply the intercept in that case. Transfer retains broad until the first complete observation. All sensory removals concern memory. Each motor keeps the ordinary real-time visual and body feedback.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md), Python 3.12, NumPy 2.5.4 and OpenCV 4.12.0, plus prior artifacts and the CL1958 camera environment. From repository root run `bash artifacts/cl1968_rebound_error/reproduce.sh --check` to verify [checksums](files.sha256), [inputs](inputs.sha256) and [tests](../../tests/test_rebound_error.py). To regenerate in an independent checkout, keep the Markdown files and [commands](reproduce.sh), with generated outputs and manifests absent in this study directory. Run the same script without `--check` on a machine with CPU 1 available. Results are exclusive-create. Times and archive pin metadata differ for regenerated files. The development pilot was recorded before all controls and comparison files existed.

Recorded CPU was **2482.45 seconds** across the saved training runs, pilots, responsive comparisons, [report](../../scripts/continual/rebound_error_report.py) and [motion audit](../../scripts/continual/rebound_motion.py). This excludes ad hoc inspection, verification reruns, builds outside the measured processes, the [chart](../../scripts/continual/rebound_summary.py) and tests.

## Earlier practice snapshot

[Proxy pilot 7](proxy7.json.gz) predates the two new isolated sign inversions and the expanded steady trial roster. Its three previous Python source versions are encoded in [these reversible edits](pilot_snapshot.json) against the archived studies. The steady, change and camera comparisons retain their own final source pins. Check every earlier pilot hash in memory without changing the checkout.

```python
from pathlib import Path
import gzip, json, hashlib

root = Path('artifacts/cl1968_rebound_error')
edits = json.loads((root / 'pilot_snapshot.json').read_bytes())
pins = json.loads(gzip.decompress((root / 'proxy7.json.gz').read_bytes()))['pins']
for name, expected in pins.items():
    source = Path(name).read_bytes()
    if name in edits:
        lines = source.decode().splitlines(keepends=True)
        for lo, hi, prior in edits[name]:
            lines[lo:hi] = prior
        source = ''.join(lines).encode()
    assert hashlib.sha256(source).hexdigest() == expected, name
print(len(pins), 'pilot sources and inputs verified')
```
