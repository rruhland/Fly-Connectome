# Earn a reversible receiving pulse before the far hit

The stock arm has normally settled by the next opponent impact, and the existing public controller begins moving before its first reliable two-fit inbound estimate. A previous low-ball teacher needed action earlier than even an improved causal stereo fit could justify. A different policy need not identify that particular ball in advance. It can learn which small, interruptible first action has positive value across the replies the actual opponent might give. [Stock body and optical timing](../tt121_recovery_memory/README.md) · [Early low-shot limit](../tt127_clamp_continuation/README.md)

TT94 predicted the next height distribution and selected a posture by average joint travel. It returned 138 versus 135 in full games but lost two exactly matched offers. TT39's fixed preload shortened games and TT56's fixed or encoder-selected hub changed no exact receive outcome. We instead estimate the paired return value of a brief **signed motor pulse** and leave the ordinary optical late controller in charge from the body that actually arrives. There is no preselected late strike and no estimate of the next hidden opponent request.

A causal outward camera track opens one opportunity near the far end of the observed trajectory. The timing-only replay bounds its coverage before spending native coaching effort. It marks 43 of 70 actual far strikes, 42 before impact and a median 119 ms ahead, with 38 between 30 and 180 ms. None of the true far impact values are visible to the actuator. [Timing-only corpus](timing.json)

The two motions separately bias the extension of the elbow and lowering of the wrist seen in broad physically credited approaches. They issue four signed bounded reference increments, capped at 0.125 rad from the starting reference, and hold only those axes for at most 12 ticks total. A stale fit, newly inward estimate or ordinary plan lease interrupts the movement at the current tick. Untouched axes and late decisions are the ordinary centered controller. The actuator does not read a simulator contact, future bounce, ground-truth event, release identity or drawn target.

## Sealed matched acquisition and transfer

Six separate measured releases with two independent ordinary draw seeds each produce twelve paired native assignments. Test both pulses and no pulse on the same start and seed, changing only the first or the next visible opportunity as assigned. The late optical search and final preexisting motor bank are fixed. A paid example requires shared exact action prefix, real far impact and near bounce. Legal landing and an ordinary opponent answer are scored separately. A pulse needs repeatable exact answered rescues on two releases, positive net exact gain, and no lost routine hit before any complete held games.

Twelve unfiltered ordinary points are independently reserved. In full games the usual actor, contextual option learner and conditional activation-matched random choice all start from the same bank and retain ordinary score credit. Nearest-context action benefits are grounded in paired physical differences, shrink toward doing nothing, require evidence from multiple training releases, and then accept only small updates from the learner's own paid outcomes. Both adaptive and random controllers use the same contextual activation gate; the random arm picks an option uniformly from the qualified set, so if only one qualifies this control cannot separate choice among options. Scores and continuation effects on naturally divergent paths remain separate from exact incoming-ball changes. [Calibration and full-game roster](protocol.json)

## The motion was early and real, but did not earn a return

All twelve acquisition triples finished. The three arms each scored 13 total returns inside their respective short evaluation caps. Ten acquisitions issued each pulse. Seven selected offers, from four distinct release IDs, completed with the same physical far impact and near bounce in all three arms. Four of those offers scored and drew a reply in all arms. The other three missed in all arms, including actual 0.991 and 1.000 m projected lows. Three issued later options reached their selected near bounce just as the cap stopped the trial and are censored, not counted as failures. Two other acquisitions never issued the selected option. The seven adjudicated options began 19–196 ms before the actual far hit. [Issued controls and referee receipts](probe.json.gz) · [Summary](summary.json)

An independent actuator-only replay checked all three control copies on 3063 and 4385. The six event tapes reproduced exactly and 7,669 CAD substeps were nonpenetrating. At the target far contacts the pulse moved the most affected encoder by 14–60 mrad and changed a joint's rate by 1.15–2.10 rad/s versus ordinary. The reached near-bounce state still differed by as much as 53–94 mrad on a joint. The result is not explained by the pulses failing to move the arm or all differences vanishing before the late decision. It does not establish that other anticipatory motor options cannot help. [Independent measured actuator and clearance audit](probe-verification.json)

Neither option earned a positive matched difference, so no contextual or online policy qualified and no full-game results are claimed. The timed cue can genuinely move the arm before the far hit. On these examples, movement through the practiced elbow or wrist directions alone was not enough to alter a return.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt131_precontact_pulse timing
python -m scripts.experimental.tt131_precontact_pulse probe
python -m scripts.experimental.tt131_precontact_pulse verify-probe
python -m scripts.experimental.tt131_precontact_pulse games
python -m scripts.experimental.tt131_precontact_pulse report
python -m pytest -q tests/test_tt131_precontact_pulse.py
```
