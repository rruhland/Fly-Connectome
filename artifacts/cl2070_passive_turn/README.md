# CL2070 · Can the arm wait for the first rebound?

**Reject the change for play.** The simulated arm recognized the first turn on 59/60 free offers, yet waiting for it lost all six consecutive powered pairs. The cue rejected 156 earlier supported motions, then fired on 24/24 balls held or suspended through plausible-looking reversals. Keep the timing reader for offline inspection only. No optical cue here establishes an unassisted drop or authorizes movement.

## What happened when the arm could react?

The arm stayed still through the first landing. It then used the same acquired motor as [CL2046](../cl2046_sight_play/README.md) with its own public observation history. Count an opening from contact two when upward blade speed exceeds 50 mm/s, and both ball rise and separation from the moving face reach 45 mm at the same time. Require consecutive openings for a pair. No role achieved a triple.

| Activation and memory | Active /60 | Median start relative to first impact, ms | Median lead to second impact, ms | Openings | Pairs | Pairs at 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Paired descent |58|−36|273|29|6|4|
| Learned appearance |58|−58|281|28|6|4|
| Paired plus four intervals |58|102|141|25|0|0|
| Stationary turn |59|125|112|22|0|0|
| Stationary turn, frozen |59|125|110|23|0|0|

Start delay uses the first impact with passive motion as a common deadline. Lead uses each active trajectory's own second impact. Waits stay in the totals.

* Measured motion of at least half a pitch count started before the second encounter on 57/60 Turn offers. Median lead from that first measurable movement was 65 ms. On 57 common second contacts, Turn reduced mean upward blade speed from 230 to 98 mm/s and simultaneous rise and clearance from 45.3 to 35.4 mm. It gained one opening and lost eight versus Paired. Of 22 openings, 16 next contacts failed on speed, two on rise and four had no third contact before expiry.
* On first exposures, Turn had five openings vs six for Paired and five for Frozen. On the next 48 it earned 17 vs 23 and 18 respectively. Updating changed 47 command histories vs Frozen, including 30 with measured rounded changes before the frozen arm's second contact. One opening was lost and none gained. No online advantage.
* Weak and dissipative groups yielded zero openings for all roles. On the camera remount Turn earned five openings with no pairs vs six and two for Paired. After restoration, eight and zero vs eleven and two. All 12 angled grasps activated on Turn, with four openings. Fewer rapid turns cannot compensate for losing pairs.

| Mean over all offers | Issued turns/s | Measured turns/s | Measured speed, rad/s | Measured jerk per speed, s⁻² | Held travel, counts |
|---|---:|---:|---:|---:|---:|
| Paired |7.00|4.10|.160|414|9.14|
| Learned |6.42|3.92|.163|393|9.68|
| Delayed |4.94|3.27|.133|409|6.19|
| Turn |4.75|2.75|.131|425|6.31|
| Frozen |6.17|3.60|.132|471|6.39|

On 37 early movement windows matched within 10% speed, rapid reversals fell from 8.22 to 6.43/s and jerk per speed from 392 to 367. Whole-window jerk per speed increased. These movement measures use the five available simulated axes with pan and roll stationary.

### Could a different movement recover the pairs?

The [CL2057 offline search](../../scripts/continual/passive_turn70_opportunity.py) kept the 59 Turn activation windows fixed and preserved the wait. It searched 28 rounds of 24 candidate motions per active offer. Under all three signed arm responses, common openings rose from 22 to 26 with four gains and no displacements. At 50 mm, openings rose from 15 to 23. It found zero pairs, including on each acting fit alone. The [fixed-window comparison](OPPORTUNITY.md) used future mechanical outcomes and knew the available interval. It did not regenerate images or determine how control expiry would change. A failed search cannot exclude a better movement. There is little evidence for training a motor on these later windows without first recovering time and resolving support ambiguity.

## What can be reviewed off the arm

[Read one saved wait1 copy](../../scripts/continual/passive_turn70_wait.py) from this checkout with Python 3.10+ and its standard library. This command uses a **synthetic** example from CL2029. No launcher, device, motor profile or camera is opened. Keep actual recordings private.

```sh
python -B -S -m scripts.continual.passive_turn70_wait artifacts/cl2029_rebound_pair/simulated-wait1.json
```

The first apparent turn on that example is reported at the 466.17 ms read. The side mark was stamped at 433.82 ms. The estimated crossing at 399.75 ms belongs to the camera's host timeline, with unknown physical exposure age. Times start at the first side stamp. `wrist_rose` reports whether the wrist also showed a rise by that read. The later 499.50 ms read permits an additional comparison of the apparent inbound and outbound arcs. They intersect 5.46 mm below the assumed contact plane. All times and geometry are estimates.

The reader assumes an independently stationary blade and cameras, a visible 40 mm ball and a 76 mm effective blade radius. It consumes only numerical marks and clocks from the [pinned waiting format](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/waiting.py), reusing the [CL2029 validator](../cl2029_rebound_pair/README.md). It uses the processing read as the conservative side completion time and ignores undated wrist marks. The logger can omit or overwrite waits. Copies can overlap. One file can contain more than one presentation. The reader reports the first qualifying turn in the available record. It cannot establish attempted drop counts or physical contact. Desk 65 lacks these complete paired waiting histories. No physical wait was read.

## Which event is visible?

Compare 13 waiting reads per offer on [CL2041](../cl2041_release_sight/README.md) original and changed views. Each set reuses 12 installations across different hand presentations. The 156 earlier negatives include 24 hidden suspensions that brake above the face. Add [two reversals per original installation](OPPORTUNITY.md). Both stop 8 mm short of contact and rise. One has a visible closed pinch, the other an unseen suspension that can brake faster. These are adversarial simulated trajectories. No real hand speed or false alarm frequency is implied.

| First signal anywhere in the window | Free original /24 | Free changed /36 | Earlier negatives /156 | Pinch reversal /12 | Hidden reversal /12 |
|---|---:|---:|---:|---:|---:|
| CL1955 strict descent |12|24|74|6|6|
| CL1955 strict then rebound |12|21|0|6|6|
| CL1965 paired descent |24|35|129|12|12|
| CL2041 learned appearance |24|22|33|0|12|
| Paired plus four read intervals |24|35|129|12|12|
| Stationary turn |24|35|0|12|12|
| Stationary turn with wrist rise |18|32|0|7|10|

The [observer](../../scripts/continual/passive_turn70.py) accepts fresh CL1955 side marks relative to the fixed blade center. A near-face low followed by at least 6 mm absolute rise must fit an incoming arc. Fit the downward speed from three successive marks before that low by removing gravity. Estimate crossing at the nominal 26 mm center gap. Require plausible outgoing speed from the new mark and a distinct, dated wrist descent. The optional wrist rise is a separate diagnostic. Estimated exposure age uses CL1955's fixed 40 ms assumption. A scene change needs a new stationary history. There is no known release timestamp, hand-color model or onset countdown in the turn detector.

Every free turn followed true contact. Median delays were 124 ms on original and 125 ms on changed views. The earlier learned cue accepted only the 12 hidden lines on original and 21 earlier negatives on changed views. All 24 near-face reversals fooled the stationary turn detector. A hypothetical unresolved support tracing the exact free path would retain 59/60 turn detections by construction. Those identical histories add no test cases.

### Does another observation distinguish the reversals?

[Post hoc](TURN_SHAPE.md), intersect the incoming arc with an independent chord from the first rising mark and the next accepted measurement after removing gravity. The median discrepancy from the expected plane was −3.9 mm on 59 free turns, −31.6 mm on 11 closed pinches and −6.1 mm on 11 hidden reversals. One in each supported group lacked a second usable mark. At ±5 mm, 44/60 free offers and one hidden reversal remained. At ±10 mm, 57 free and ten hidden reversals remained. No visible pinch passed either threshold. Requiring the earlier learned cue by the turn kept 46 free, no closed pinches and all 12 hidden reversals.

The extra measurement cost a median 33 ms. Among all 59 readable free turns, median lead before a second passive impact fell from 138 to 97 ms. More than 67 ms remained on 41 vs 59, and more than 133 ms on 11 vs 30. Compare [CL1955's public elbow and wrist response timing](../cl1955_field_vision/README.md). Physical image age, exposure blur, scale and mechanical response may differ. This comparison was never supplied to an earlier action.

### Which wrist mark would be paired?

The [pinned Desk reader](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py) can take the latest completed wrist mark within the allowed window. CL2046 chooses the nearest timestamp. The [supplementary check](PAIRING.md) kept the same images under both assignment rules in 24 simulated CL2029 drops with no hand. At 4.81 ms side processing, 64 of 228 assignments changed on standard cameras and 40 of 212 on stressed cameras. At 4.5 ms the counts were 64 and 39. Neither pairing comparison changed any first turn time. The latest rule at 4.81 ms left a median 148 ms before a second passive contact on standard views, 123 ms on stressed views. These numerical results in [the separate comparison](pairing.json.gz) do not cover physical camera delivery, hand confusion or a moving wrist.

## How to check the experiment

[Protocol](PROTOCOL.md) · [Active comparison](../../scripts/continual/passive_turn70_live.py) · [Supported challenges](../../scripts/continual/passive_turn70_scene.py) · [Scores](summary.json) · [Checks](../../tests/test_passive_turn70.py) · [Decision](decision.csv)

The active comparison reuses all 12 simulated [CL2046 installations](../cl2046_sight_play/README.md) with five offers each. These 60 active offers are a different roster from the 60 stationary free examples above, with some overlap. Every attempt starts anew at stationary Ready. The first offer in each installation matches one of the earlier stationary histories. A grip angle changes for one offer, both cameras move for the third and return for the last two. The underlying optical pipeline uses two 640 × 480 MJPG streams, wrist rotation, 11 samples per exposure, real image detectors on synthetic backgrounds and hands, irregular timestamps, missing detections and different camera ages. To keep the comparison exact we inherit CL2046's side processing delay of 4.5 ms, distinct from the 4.81 ms public fit in CL857. The controller samples at 30 Hz. Neither the lens assumptions nor the actuator fits certify the physical setup.

Preserve CL2039's acquired unconditional pitch rates and CL1992 memory update on the acting role's own prior public observations. Frozen retains normal within-attempt feedback and receives no between-offer writes. None of the new roles receives a camera-angle calibration. Paired and Learned use CL2046's archived active trajectories. Delay waits four intervals after the paired cue and requires a fresh read. Turn keeps the optical history with no earlier command, starting the existing feedback motor on the measured reversal. All acting inputs are public. The original image features retained for hash and prefix checks do not feed the Turn decision. No backpropagation or planner. This is bounce-specific observation research with a previously acquired bounce motor. No table-only zero shot, retention or physical improvement claim.

`stationary.json.gz` records all signal times and available shape checks. `supports.json.gz` contains the new stress marks and image hashes. `room-*.json.gz` stores command, feedback, optical and memory histories. `outcomes.json.gz` stores contact, failure and divergence records. Each active grade vector in `summary.json` gives total powered returns then offers reaching one, two, three, four and eight. Time quantiles are the 10th, 50th and 90th percentiles. Speed, jerk, jerk per speed and rapid reversals per second are ordered as in CL2046. Holding travel is in counts over 500 ms after control.

Use the repository root and [CL1725 environment](../cl1725_preparation_effect/README.md) with the earlier pinned dependencies. A fresh rebuild in a separate copy needs only this study's Markdown and shell files in its artifact directory. Omit `--check` there. Rebuilding requires CPU 4 in the taskset mask. CPU times vary. No command here accesses hardware.

```sh
bash artifacts/cl2070_passive_turn/reproduce.sh --check
```

The [reissue](../../scripts/continual/passive_turn70_score.py) checked 21,600 decisions across the three earlier and three new roles, including the earlier frozen comparison. All 168 distinct new active simulation tapes, including waits, had dense replays and a held continuation. Common images and input marks were checked through the first differing command. The main runs used 583.46 CPU seconds including 470.01 for active comparison, 24.75 for new reversals, 54.15 for mechanical search, 20.86 for pairing and 13.68 for analysis. This excludes builds, tests, development, a pairing serialization failure corrected before recording and inspection. No wall-clock guarantee. No change to hardware, calibration, launcher, permissions, limits or standard players. Any physical comparison still requires separate authorization, attendance, an independent stop and bounded setup.
