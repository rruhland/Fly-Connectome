# CL2142 · Can the arm prepare before the first impact?

**Do not advance this player.** In the ordinary reconstruction, starting on descent helped the next contact on 12 more of 64 drops. It still produced only two powered pairs and no triples. In the higher reconstruction the early wrist estimate cost ten pairs. Carrying optical learning between drops changed real-valued commands and subsequent simulated measurements but gave exactly the same powered sequence as resetting on both desks.

[Inspect each drop and change the permission time](timing.html) · [Scores, gains and movement by condition](DETAILS.md) · [Protocol](PROTOCOL.md)

These are rolling simulations at 8/4 with a maximum target displacement of 34 counts. No real arm, launcher or supervisor change. **External permission is hypothetical.** A downward mark or rebound can come from a ball still held by a person. Neither establishes release, hand clearance or a safe movement interval. No hardware observation here supplies permission. An attended experiment would still need a separately verified clear field, reliable visual reacquisition after release and measured blade settling. Do not time a release or raise a motor limit from this study.

## How much time is usable?

The optical comparison used the same rolling side and wrist marks with [CL2132](../cl2132_clock_power/README.md) host timing. The simulator retained the stationary setup history. Only the benchmark converted the modeled release into an external yes or no at the current read. The gate could inhibit a new start. A blocked event expired immediately, and a later start needed a fresh indication. Neither the motor nor the optical estimators got the gate schedule, release stamp, setup, future pose, impacts or flight labels.

* On 128 [inhibited drops](window.json) nothing moved. The earlier upturn arrived a median 97 ms after passive impact at ordinary height and 110 ms after it higher up.
* A descending side-camera gap with a recent moving wrist track arrived at least one 30 Hz period before the first passive hit on 54 ordinary drops but only 13 higher. As specified in the [wrist follow-up](WRIST.md), the linked player can supplement a fresh side position with a prior wrist bearing mapped by [CL2106](../cl2106_wrist_entry/README.md). This [increased higher availability to 52](relay.json). Both players keep the upturn fallback.
* In the moving test, the linked player acknowledged a changed target before impact on 64 ordinary and 53 higher attempts, a median 53 ms before contact in each panel. The encoder first reported movement before contact on only 26 and 23. Whole measurement intervals can pass between issuing a reference and observing its effect. Local simulated blade speed at first impact had medians −14 and −19 mm/s. The first stroke usually gave up some rebound height.

The time columns below count starts, changed targets acknowledged, and samples with a changed encoder, all strictly before the actual first impact. Score columns count streaks of at least one, two and three powered returns among all 64 offers. The original permission, modeled release and +50/+100 ms gave exactly the same complete paths for both heights.

| Permission assumed | Ordinary time counts | Ordinary scores | Higher time counts | Higher scores |
| --- | ---: | ---: | ---: | ---: |
| Withheld | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Prior through +100 ms | 64 / 64 / 26 | 45 / 2 / 0 | 53 / 53 / 23 | 34 / 8 / 1 |
| +150 ms | 58 / 49 / 6 | 37 / 2 / 0 | 53 / 53 / 23 | 34 / 8 / 1 |
| +200 ms | 13 / 7 / 0 | 38 / 1 / 0 | 42 / 42 / 5 | 42 / 10 / 1 |

On the higher desk 42 linked starts used the wrist estimate. In 30 of those cases the visual stream expired without another contact, 24 by 500 ms from release. The other 22 starts, split evenly between paired descent and upturn, all reached the next impact. Earlier detection does not guarantee a usable track. The two triggers see different releases and this breakdown is descriptive. The paired intervention below removes only the supplementary wrist estimate, retaining both cameras.

## Separate effects of onset and movement

A powered return starts at **contact two**, requires local upward speed over 50 mm/s and at least 45 mm of simultaneous rise and separation before the next hit, loss or expiry. A streak stops at its first failure. A wait scores zero. A recovered hit after a failed stroke cannot extend the run. Main counts are one / two / three / four. The earlier motor is the frozen CL2123 blend from the 8/4 CL2132 comparison. The earlier upturn uses [CL2111](../cl2111_reversal/README.md).

| Simulation | Learned linked | Previous linked | Learned paired | Learned upturn | Previous upturn |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ordinary](ordinary.json) | 45 / 2 / 0 / 0 | 40 / 1 / 0 / 0 | 45 / 2 / 0 / 0 | 35 / 1 / 0 / 0 | 33 / 2 / 0 / 0 |
| [Higher](higher.json) | 34 / 8 / 1 / 0 | 34 / 8 / 0 / 0 | 48 / 17 / 0 / 0 | 48 / 17 / 0 / 0 | 48 / 18 / 0 / 0 |
| [Ordinary, images 33 ms older](slow.json) | 35 / 2 / 0 / 0 | 30 / 0 / 0 / 0 | 35 / 2 / 0 / 0 | 20 / 0 / 0 / 0 | 20 / 1 / 0 / 0 |
| [Higher, images 33 ms older](slowhigh.json) | 33 / 6 / 0 / 0 | 33 / 4 / 0 / 0 | 48 / 10 / 0 / 0 | 48 / 8 / 0 / 0 | 48 / 9 / 0 / 0 |
| [Ordinary, writes 9 ms later](delayed.json) | 41 / 2 / 0 / 0 | 39 / 1 / 0 / 0 | 41 / 2 / 0 / 0 | 32 / 1 / 0 / 0 | 30 / 2 / 0 / 0 |
| [Higher, writes 9 ms later](latehigh.json) | 34 / 8 / 0 / 0 | 34 / 8 / 0 / 0 | 48 / 14 / 0 / 0 | 48 / 13 / 0 / 0 | 48 / 16 / 0 / 0 |
| [128 new offers](novel.json) | 62 / 17 / 5 / 2 | 60 / 18 / 5 / 0 | 69 / 20 / 5 / 2 | 64 / 11 / 1 / 1 | 65 / 13 / 1 / 1 |

Each installation has eight consecutive opportunities, with physical state settled between attempts. Simulated arms keep the same memory policy for the sequence. In the new setups the player encountered different responses, camera placement, delays, image loss, release positions and tilt. The optical stress shifts exposure age at fixed delivery. Simulated optics use projected marks. No extra decoded-camera trial here.

Against the earlier linked movement on identical public starts, learning gained five ordinary openings and lost none. Omitting the most favorable installation leaves three extra openings but no extra pair. The single higher triple disappears with either timing stress. On unfamiliar setups there were three gained and three lost triples, one lost pair and two extra fours that both disappear on one omission. The best new streak was five. Resetting between attempts changed issued targets and subsequent readbacks in 54 ordinary and 30 higher trials with no changes in their scores. For new setups the carry arm gained one triple but lost one pair against reset. These results give little evidence for cross-drop adaptation.

Even hindsight selection per drop across the learned and previous linked and upturn players plus the direct linked player would have given 47 / 3 / 0 ordinary and 49 / 23 / 1 higher. This is a finite union of observed trajectories, unavailable to a controller. It does not bound what the arm could do with other skills.

## Why did the practice improvement shrink?

The [practice plan](PRACTICE.md) added 12 recurrent units driven by optical gap, velocity, observed blade displacement, reference history and encoder response. The [readout](../../scripts/continual/first_rise142_drive.py) projects them into three pitch rates alongside the earlier motor. A differentiation-free population fit adjusted 84 coefficients over 512 updates, selecting update 128 by the fixed validation objective. Only the nine optical response coefficients and update count carry to the next eligible attempt. The movement receives ordinary cues and feedback. There is no approach script or future search.

The approximate practice stream supplied a simpler downward indication and did not model the full paired-camera acceptance process. On [2,304 separate projected offers](screen.json), the learned movement achieved 1,413 / 441 / 157 / 66 against 1,343 / 409 / 131 / 33 for the frozen blend on early starts. Restricting both to upturns gave 1,106 / 288 / 94 / 32 versus 1,099 / 301 / 91 / 22. The early reset control achieved 1,412 / 437 / 151 / 64. Mean vertical travel during the simulated half-second hold increased from 35.8 to 41.4 mm versus the earlier early-start player. No arm on this screen had a first impact over 50 mm/s upward.

The [direct diagnostic](DIRECT.md) removed the entire inherited motor below the recurrent readout. Its 96-update pilot failed the first-speed requirement, so practice stopped. Its learned movement later achieved 44 / 1 / 0 and 34 / 9 / 0 linked. An independent [feasibility check](OPPORTUNITY.md) replayed the sampled direct readout with the most fast first hits on the original small random pilot. It produced [ten and two powered first contacts](opportunity.json). **None of those twelve was followed by a powered second hit.** Across all drops this readout produced just one ordinary opening and ten higher, with 26 abrupt elbow turns on the ordinary desk. These probes show that simulated first-hit speed is reachable under the assumed permission. The learned players did not turn that possibility into sustained strokes.

## Smoothness and verification

At ordinary height the linked player made four abrupt shoulder reversals versus one for the prior upturn, with mean measured jerk 126 versus 117 rad/s³. Median three-dimensional blade travel during the first 500 ms after expiry rose from 10.8 to 16.9 mm. Higher, shoulder turns increased from three to nine and travel from 15.5 to 24.3 mm. The lower mean jerk of 99 versus 122 higher includes many short attempts. Median travel in the following 500 ms remained 1.3 mm ordinary and 1.6 mm higher for the new movement. Each abrupt turn requires two opposite adjacent changes of at least two counts each at read times. Jerk uses a two-second 30 Hz grid. The reference stayed bounded, while simulated joints passed ±34 on 59 and 55 linked offers. Modeled excursions are uncertain, especially for shoulder reversals. These holds follow actual simulated expiry and timing stops. They do not test every possible surprise interruption.

The [independent scalar reissue](../../scripts/continual/first_rise142_verify.py) matched 189,296 public reads over 5,120 rolling attempts. It used the same cue definitions with a separate optical observer, rate arithmetic and replay state. Dense field reconstruction checked 3,731 distinct paths, acknowledgments, grades and hold distances. The [additional sample](probe.json.gz) contributed 4,490 verified reads over 128 more attempts. Historical upturn controls matched CL2132 exactly on the shared panels. All comparisons use development data. No protected trials or motor writes.

## Reproduce

From the repository root with the project environment, run these modules in order. Existing fits are loaded and verified. Generating new fits uses the acquisition and direct modules on an empty result directory with the six plan documents present. Successful timed stages took 573.97 process CPU seconds including 221.22 for the main rolling attempts and 85.46 for scoring them. Timers exclude some compilation, startup, serialization, development checks, tests and viewer assembly.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONPATH=.:src
for stage in window relay train direct screen panel score opportunity view tables
do
    taskset -c 2 .venv/bin/python -m scripts.continual.first_rise142_${stage} || exit 1
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_first_rise142.py
sha256sum --quiet -c artifacts/cl2142_first_rise/files.sha256
```

[Transfer comparisons](TRANSFER.md) · [Decision](decision.csv) · [Checksums](files.sha256)
