# SO-101 bounce setup review

These checks work from saved files on the `table-tennis` branch. They have no motor or camera connection. They cannot authorize a drop, motion or stop. The research player still needs simulation work before an attended trial.

## Replay a saved Ready session and keep learned arm response

[Download the offline reader](../../artifacts/cl1451_receipt_bundle/receipt-bundle.zip) and [try two simulated drops](../../artifacts/cl1451_receipt_bundle/README.md). Extract the archive and run `python replay.py example` from its folder with Python 3.10+ and NumPy. From this checkout the equivalent command is

```sh
python -m scripts.continual.receipt_identity artifacts/cl1300_ready_feedback/example
```

The [reader](../../artifacts/cl1450_receipt_identity/README.md) learns from recorded commands and encoders. Use an ordered set of numeric Ready v3 files from one arm and clock session. Keep saved histories outside the data directory. For the [original forecast reader](../../artifacts/cl1444_renew_stream/README.md), use `python -m scripts.continual.renew_stream artifacts/cl1300_ready_feedback/example`. Its saved profile uses an earlier format and a repeat can be counted twice after a clock offset. Both readers give relative pitch proposals without absolute hardware limits. Neither sends commands. These replays do not show what would have happened if the arm had moved differently.

## Check the empty paddle before a drop

[Download the still-image reader with simulated examples](../../artifacts/cl1425_still_check/still-check.zip) and follow the [quick start](../../artifacts/cl1425_still_check/START.md). It needs only five stationary saved pictures from each camera. Use separate folders, raw 640 × 480 frames and an empty dark paddle with a red rim. Leave wrist pictures in camera orientation. From this checkout you can run

```sh
python -m scripts.continual.still_check path/to/side path/to/wrist
```

Check whether the paddle was visible throughout both sequences. The estimates can agree and still be wrong. [Results on saved simulation images](../../artifacts/cl1425_still_check/README.md) illustrate the limits. Never use this as a physical correction, safety check or release signal.

## Check recorded jitter and available movement

[Download the offline movement reader](../../artifacts/cl1407_servo_review/servo-review.zip) and [try the examples](../../artifacts/cl1407_servo_review/START.md). It uses Python and NumPy. The examples include public recordings and two simulated drops. From the repository, review your own saved numeric Ready v3 session or a Desk 65 format readings CSV with

```sh
python -m scripts.continual.servo_review my-session --save first-review.json
python -m scripts.continual.servo_review my-next-session --resume first-review.json
```

The report lists unexpected changes in joint direction, including when the target was held, and checks for movements outside the simulation's pitch range. A saved Ready home and joint limits give the range available at activation. The CSV omits these bounds. The reader missed all three abrupt reversals during holds in the [public development recordings](../../artifacts/cl1406_servo_distribution/README.md). Keep profiles private and separate from the earlier pitch replay format.

## Check whether a release pattern repeats

From the checkout, run the side-camera comparison on your saved session folder of ordered Ready v3 numeric JSON files or paired Desk 65 CSV files. One simulated example is included.

```sh
python -m scripts.continual.image_shift artifacts/cl1300_ready_feedback/example
```

Look at `summary.mae` for the average error in held ball radii on later usable attempts. Lower is better. If `mean` beats `still`, earlier releases helped predict the horizontal position at the second visible low. Check `usable` against `attempts`. Skipped releases can be the hardest ones. The [Desk 65 result](../../artifacts/cl1413_image_shift/README.md) reversed in simulation. This is a check of camera evidence only. It cannot establish contact, estimate true spin or select a physical adjustment.

## Replay the optical lessons a Ready session could supply

For one chronological folder of non-demo numeric Ready v3 files, use the following from the checkout. The example has two simulated attempts.

```sh
python -m scripts.continual.tilt_record artifacts/cl1300_ready_feedback/example
```

The reader uses each completed flight to update its estimate for the next attempt. It assumes a fixed camera and grip throughout that folder. The prior starts at zero relative to the first saved activation reference. `observed` combines changes from the person releasing the ball, the mounting angle, optics, contact and arm motion. A positive or negative residual does **not** specify a physical adjustment.

- `full` indicates that two lows were identifiable in the side image. A partial flight can also provide a lesson.
- `incoming_fit` means the approach was measurable. If false, the estimate includes uncorrected incoming motion.
- `pose_fit` means the reader could interpolate joint pitch at forecast contact. Otherwise the reference at activation stands in for it.
- `inactive` and `no lesson` leave the learned examples unchanged.

The public Desk 65 CSVs lack required fields. See [reconstruction errors and limitations](../../artifacts/cl1415_tilt_record/README.md). Keep using the original recorded commands and references. This tool never prepares or commands the arm.

## Carry arm memory between saved sessions

Download the [offline replay kit](../../artifacts/cl1392_ready_kit/ready-replay.zip) and follow the [quick start](../../artifacts/cl1392_ready_kit/START.md) to try two simulated drops. The reader takes the recorded camera marks and encoder readings one exchange at a time. After each attempt it updates its estimate of how the arm responded. Keep separate profiles for different arms and cadences.

From the repository root, use two folders containing numeric Ready v3 JSON files in recording order, one clock session per folder. Put new profile files outside those folders.

```sh
python -m scripts.continual.pitch_stream first-session --save arm.json
python -m scripts.continual.pitch_stream next-session --resume arm.json --save updated.json
```

This version uses a 40 ms side camera estimate and an activation-relative reference. It keeps the rebound cue neutral, accepts recorded activation and replays through recovery. It uses the actual recorded pitch commands for the next observation. External joint limits can change the relative proposals. See [replay checks](../../artifacts/cl1390_pitch_stream/README.md) and [recorded prediction results](../../artifacts/cl1392_ready_kit/README.md).

## Replay the return to Ready

With NumPy installed, compare proposed pitch commands to the recorded ones on two simulated example drops.

```sh
python -m scripts.continual.ready_return artifacts/cl1300_ready_feedback/example
```

For a saved session use a folder containing only numeric Ready v3 drop JSON files in timestamp filename order from one clock session. Include camera marks, the resting blade survey, wrist availability times in `onset.wrist` and the original exchanges. This check needs the JSON records. Use `--json` for the individual increments in encoder counts, or `--delay-ms` for a **previously** estimated camera age between 20 and 80 ms. The default is 40 ms. The held `home` reference may already include trim. If absent, the reader centers at activation.

The reader reconstructs a single next shoulder, elbow and wrist pitch change at a time for the first 600 ms after recorded activation. Each proposal starts from the recorded command history. The arm response estimate and the rebound observed after a second low carry to subsequent drops within this invocation. `same as recorded` counts exact matches across all three axes. A recording made with another controller can legitimately differ. No proposal is sent anywhere. See [simulation and calibration limits](../../artifacts/cl1387_ready_return/README.md).

## Forecast the next rise

With NumPy installed, replay the two simulated examples from the repository root.

```sh
python -m scripts.continual.flight_revision artifacts/cl1300_ready_feedback/example
```

For your own saved records, use a directory of timestamp-ordered, numeric Ready v3 drop JSON files from one session, or a paired Desk 65 export with `optical.csv` and `readings.csv`. The paired CSV files take precedence. The reader only uses saved data and starts with fresh local memory each invocation. Use the same camera and joint conventions. It cannot decide whether a real drop or movement is safe.

The reader forecasts how far the ball will rise after its **second** apparent contact. Times are milliseconds relative to activation, heights in mm.

- The `at` field gives the time of the first visible rise. At that point `frozen` uses earlier simulation practice. `adapt` weighs that forecast against outcomes of similar prior openings and a passive estimate. A low `transfer` weight means the early commands and measured movement differed from familiar examples.
- At `when`, the next usable image, `revision` updates the simulation forecast. `blend` combines the update with local experience. These fields are absent if the next image was unavailable or too late for the image interval check.
- `observed` estimates the later rise from camera gaps and encoder travel. `margin` compares the estimated second impact time to the revision time under a 40 ms delay assumption. A negative margin indicates the revision probably arrived too late. Only earlier completed drops contribute to `n`, the number of local lessons.
- A row with only `n` lacked the observations for a forecast. An absent lesson supplies no outcome. These estimates can be wrong even when every field is present. See [tests on earlier players](../../artifacts/cl1374_flight_revision/README.md).

## Compare recorded joint movements

With NumPy installed, try the two simulated examples in the repository. The command compares each movement with the other and prints a summary. It never sends commands to the arm.

```sh
python -m scripts.continual.sequence_overlap artifacts/cl1300_ready_feedback/example artifacts/cl1300_ready_feedback/example
```

Replace the first path with a reference session and the second with the session to review. Either can be a folder of numeric Ready v3 drop JSON files or a Desk 65 format readings CSV. Use the same joint conventions. Exact duplicate motion tapes are excluded from their own reference bank.

For each set of three successive commands containing movement, `requests` counts close matches on all three pitch axes. `both` also requires the corresponding encoder changes in the same reference window to match. The tolerance is two counts for each change. `opening` covers windows ending in the first six commands. Windows need all three subsequent readings with intervals of 20–50 ms. If there are few request matches, the reference says little about how that arm would respond to the new commands. The comparison does not establish readiness or identify a hardware fault. See [CL1363](../../artifacts/cl1363_sequence_overlap/README.md).

## Estimate a rise between frames

From the repository root with Python and NumPy, try the two simulated examples.

```sh
python -m scripts.continual.arc_crossing artifacts/cl1300_ready_feedback/example
```

Replace the folder with one timestamp-ordered session of original numeric Ready v3 drop JSON files. Output goes to the terminal. The reader only uses saved records. A folder with paired `optical.csv` and `readings.csv` takes precedence over JSON.

Look for `absolute` in each drop. It uses the original side-camera ball positions and estimates how far the ball rose after the second apparent impact. `rise_mm` is the estimated rise. `offset_ms` gives the fitted impact time relative to the second visible low. `residual_mm` measures disagreement with the fitted path. `speed_mm_s` estimates the paddle's upward speed from the encoders. `approach` and `departure` are signed vertical ball speeds in m/s. A missing estimate appears as `null`.

The entries labeled `10`, `40` and `70` reconstruct the ball path from the ball-to-paddle gap and motion readings under three possible camera delays in milliseconds. These are the only estimates available from the paired CSVs. They were more sensitive to timing and less accurate than original positions in [simulation](../../artifacts/cl1348_arc_crossing/README.md). The method assumes a fixed side view and enough frames on both sides of a low. It cannot verify physical contact or tell the arm when to move.

## Recognize a familiar arm

[Download the offline motion reader](../../artifacts/cl1315_body_choice/body-choice.zip) · [Quick start](../../artifacts/cl1315_body_choice/START.md) · [Evaluation](../../artifacts/cl1315_body_choice/README.md)

Extract the ZIP. With Python 3.10 or newer and NumPy, run this from the directory containing `later.csv`.

```sh
python -m motion.body_choice later.csv --profile desk-early.json
```

The reader uses earlier Desk 65 experience alongside a table-trained model. It learns how much to trust each from joint feedback. The included example should give about .06976° mean error predicting the next measured joint change. The quick start shows how to save separate sessions for reuse on local numeric Ready v3 histories or Desk 65 readings CSVs. Keep profiles local because they include motion examples. The result says how well the model predicted recorded movements. It cannot tell you whether the paddle is secure or the arm is ready to move.

## Replay the short-flight learner

[Download the standalone reader with examples](../../artifacts/cl1306_ready_history/ready-history.zip) or read the [quick start](../../artifacts/cl1306_ready_history/START.md). This uses only Python 3.10 or newer. From the repository, try

```sh
python scripts/continual/ready_history.py artifacts/cl1300_ready_feedback/example
```

Replace the example folder with a single session of original numeric Ready v3 drop JSON files in timestamp filename order. The reader uses the saved activation and recorded reference history. It keeps up to 250 ms of prior joint readings to account for late activation. If the first inferred crossing lacks the necessary encoder samples, it skips the lesson. It shows the carried optical estimate, the predicted next arrival, how often the short-flight expert could contribute and what the observation taught. See the [simulation validation](../../artifacts/cl1306_ready_history/README.md). This is a partial controller replay. It cannot run the arm, infer release, verify physical contact or establish safety. The public paired CSV export is missing fields. Use the next report for that format.

## Review a session

[Open the example report](../../artifacts/cl1292_ready_report/desk65.png) for the eight public Desk 65 activations. To create one locally from an existing folder of version 3 numeric Ready drop files, run this from the table-tennis checkout with Python and NumPy.

```sh
python -m scripts.continual.ready_report /path/to/runs/ready/drops session-review.html
```

Open the resulting HTML in your browser. The command creates a new file and refuses to overwrite an existing one. It reads a single session in timestamp filename order. For paired exports, point it instead at a folder containing both `optical.csv` and `readings.csv` with the public Desk 65 field names. If both formats are present, it uses the CSVs. Only corresponding joint traces for optical activation IDs enter a paired review. The report contains derived camera and motion measurements. Keep reports local if the records are private.

- **Camera** strips show the side ball, side paddle and wrist ball by read time. Gray means a missing mark on a delivered frame. Orange identifies enlarged marks against the historical Reactive 8 comparison. For a local log the first five consecutive paired ball and face observations before activation define the radius scale. Without them the size test and low-to-low motion measurements are unavailable.
- **Motion** compares initial encoder response to simulated practice. The last column compares three predictions of the next joint movement using the actual previous commands. Frozen keeps the original weights. Reset adapts within one drop. Online also uses previous drops. Only continuous, ordered joint records at the expected cadence receive scores. Rerun the same folder to review it from the same starting weights.
- **Interpretation** depends on the recorded camera and grip. A larger visible radius can accompany blur. An unusual axis can reflect timing, load, pose or actuation. [The benchmark](../../artifacts/cl1292_ready_report/README.md) documents the evidence and limits. No report establishes readiness to move.

## Read the original Ready drop logs

If you still have the version 3 files from the real-bouncing Ready app, this is the shortest path. Use a local folder of **numeric drop JSON files from one session**. No CSV conversion, video, upload, camera connection, new calibration movement or physical trial is needed. Python and NumPy are sufficient. Run the reader from the table-tennis checkout, pointing it at the existing recordings.

```sh
python -m scripts.continual.paddle_future /path/to/runs/ready/drops
```

You can also supply individual files in chronological order. Try these two **simulated** examples first.

```sh
python -m scripts.continual.paddle_future artifacts/cl1280_paddle_future/sample-1.json artifacts/cl1280_paddle_future/sample-2.json
```

The reader processes the original timestamp filenames in order. Use a separate invocation for a different camera setup, arm or clock session. It carries learning across files within one run and saves nothing. Add `--json` for numeric output. It reads version 3, non-demo desk logs with `active`, `samples`, `marks` and `exchanges`. It does not open the clips folder. Only the full numeric logs retain the paddle centers needed here. The public Desk 65 optical CSV omits them.

- **Camera** shows how well joint measurements and the previous references predict where the paddle will appear 100 ms later. Lower error in vertical pixels is better. Compare Online with Frozen and Reset over later drops. Cold starts with no simulated training. Recent keeps the latest observed center. Scored shows how often the later image was available. Missing marks do not teach the predictor.
- **Joints** compares the next measured change with a frozen model and a model updating as the session unfolds. The opening comparison highlights unusual movement during the first five intervals. It can run without a visible paddle. Missing commands, cadence breaks or discontinuous references can prevent a joint score.

[Validation and limits](../../artifacts/cl1280_paddle_future/README.md) cover simulated logs and a separate replay of public joint data. Image error does not indicate contact, safety or readiness for real motion.

## Check interrupted tracks

These two offline tools estimate what went missing and separately test themselves by hiding observations that were originally visible. Both use Python and NumPy. Only a visible, unmasked measurement teaches the model. No interpolated positions are saved as measurements. Neither tool can validate a motor action.

**Paddle center from Ready logs.** Use the same version 3 drop files as above. During the first 600 ms the reader uses the resting center, timed encoder measurements and references to estimate a missing paddle center even if the ball is also hidden. It needs three pre-activation face detections in the last 300 ms. A missing camera frame with no timestamp gives no query. Each run should cover one session. For a simulated example run

```sh
python -m scripts.continual.face_gap artifacts/cl1280_paddle_future/sample-1.json artifacts/cl1280_paddle_future/sample-2.json
```

**Ball position relative to the paddle.** Use a Desk 65 optical CSV in the [camera log format](#check-what-the-camera-learned-from-earlier-drops). There must be at least two previous usable paired observations and a recent measurement within 120 ms. The reader reports lateral and vertical errors separately in held ball radii. It cannot reconstruct the ball from the paddle alone.

```sh
python -m scripts.continual.ball_gap /path/to/optical.csv
```

With either command, add `--json` to include estimates for naturally missing marks. Only the artificial gaps have a known reference for scoring. For the paddle the test removes 260 ms of visible centers at a time. For the ball it removes two marks out of seven after initialization. Compare Online against Reset and Frozen on later drops. The [paddle benchmark](../../artifacts/cl1284_face_gap/README.md) uses simulation. The [relative ball benchmark](../../artifacts/cl1286_ball_gap/README.md) includes replays of public real-arm data. Height estimates remained unreliable during longer losses.

## Start with one folder

The offline review needs only Python 3.12, NumPy and OpenCV in a checkout of this branch. The default project install omits OpenCV. In a fresh Python 3.12 virtual environment, run the following from the repository root.

```sh
python -m pip install numpy opencv-python-headless
```

Skip installation if NumPy and `cv2` already work. The clean environment check used NumPy 2.5.5 and opencv-python-headless 5.1.0.95. Try the single-picture check with a simulated paddle first.

```sh
python -m scripts.continual.frame_fit artifacts/cl1200_frame_fit/0-original-empty.png
```

Compare the [initial view](../../artifacts/cl1200_frame_fit/0-original-high.png) to the [adjusted view](../../artifacts/cl1200_frame_fit/0-fit-high.png) with the ball held high. Neither picture of the ball went into the recommendation.

For your own saved data, put any combination of these inputs in one local folder.

| Folder contents | What you get |
|---|---|
| `empty.png` | A rough direction and distance for repositioning the external camera from one 640 × 480 picture of the stationary paddle without a ball. Assumes a dark face with red rim, 152 mm across, and 540 px focal length. Distance is along the viewing axis. |
| `side/` and `wrist/` | Visibility checks on consecutive pictures of the same stationary hold. Keep both sets in camera orientation. See [image requirements](#check-the-two-views). |
| `optical.csv` | Timing predictions from the falling ball and the first visible rise. Use a single camera setup per file. |
| `readings.csv` | A replay of Desk 65 joint measurements, with the next movement predicted before each update. See [recording format](#carry-motion-experience-across-saved-recordings). |

```sh
python -m scripts.continual.offline_ready path/to/export
```

If both logs are present the tool checks their activation order and read times. Use the [camera format](#check-what-the-camera-learned-from-earlier-drops) and [motor format](#carry-motion-experience-across-saved-recordings) below. The timing columns show the predicted time from activation to the second visible low. **Frozen** uses the starting assumptions. **Adapted** uses earlier drops and the current descent. **At rise** revises the estimate after the first upward mark. Compare all three to **Observed**. An optical low is only an image measurement.

To carry experience between recordings, use chronological exports from the same arm and read cadence. At least one CSV is required to save. Use a new output name each time.

```sh
python -m scripts.continual.offline_ready path/to/export --save session-1.json
python -m scripts.continual.offline_ready path/to/later --resume session-1.json --save session-2.json
```

Add `--new-view` on a later run if the camera setup or ball changed. This clears the camera lessons while keeping arm experience. For a different arm or command cadence start a new profile. Keep profiles local. They include recent joint examples, fingerprints and optical statistics. The [resume test](../../artifacts/cl1218_offline_ready/README.md) matched uninterrupted replay exactly. On the archived recordings the first estimate still missed by about 100 ms. No live controller reads these profiles.

## Review repeated drops in one recording

Use this for **saved footage of a known stationary paddle and camera**. The tool can find several attempts in a single side video. Try the [simulated example](../../artifacts/cl1233_drop_session/session.mp4) first.

```sh
python -m scripts.continual.drop_session artifacts/cl1233_drop_session/session.mp4
```

For your own saved recording, replace the path with a 640 × 480 upright side video or a folder of pictures in filename order. Optionally append `--wrist path/to/wrist.mp4` for an independent visibility count in raw gripper camera orientation. The views are not synchronized. Add `--json` for frame indices and full measurements.

Use a dark blade with a red rim and an orange ball. Each attempt needs at least five clear frames with the ball held over the middle of the paddle, then a visible descent, rebound and peak. Review the reported frames against the footage. A descent with no recognized hold can go uncounted. For that case, see [partial falls](#when-the-ball-enters-the-frame-mid-fall). Leave active footage out. The tool cannot prove a paddle was stationary.

The [example](../../artifacts/cl1233_drop_session/README.md) has six descents, including two skipped attempts. The most recent accepted estimate often helps on the next drop. An unexpected change can make that estimate misleading. History stays within the command and never updates the live arm.

## Check a saved stationary-paddle clip

For a rough rebound estimate without CSV logs, use an existing 640 × 480 color video or a folder of original camera stills in filename order. The camera and paddle must be stationary throughout. Include one orange ball held above the center of a dark paddle with a red rim for at least five clear frames before release. The recording should show one fall, the rebound, the first peak and the start of the next descent. Use the upright side view. Do not use active arm footage. The tool cannot reliably detect an arm that moved.

Try the two simulated clips included with this checkout. They need no separate recording, camera, motor or Python simulator.

```sh
python -m scripts.continual.passive_view artifacts/cl1225_passive_view/side-0.mp4 artifacts/cl1225_passive_view/side-1.mp4
```

For other saved clips, replace the two paths with local MP4, MOV, AVI or MKV files or folders of JPEG, PNG or BMP frames. Video decoding depends on the installed OpenCV build. Use one setup per command, clips in chronological order. Add `--json` for a machine-readable report. Observations carry across the listed clips only. A new invocation starts fresh.

Check the reported low and peak frame numbers against the recording. Heights are in held ball radii above an estimated contact point. Apparent rebound is the square root of the fraction of drop height regained. For example, .6 corresponds to a rise of about 36 percent. The pooled estimate averages those fractions before taking the square root. The last clip may be more useful after something changes. A missed estimate leaves the history intact. Tilt, perspective, spin and deflection can change the result. Do not use it as a material coefficient, a hardware readiness decision or a command. No learner profile is modified. See [results](../../artifacts/cl1225_passive_view/README.md) and [failure cases](../../artifacts/cl1226_passive_challenge/README.md).

### When the ball enters the frame mid-fall

For the same stationary setup, try the [partial view review](../../artifacts/cl1230_partial_view/README.md). It can estimate the incoming speed even if the ball starts above the picture. The example is simulated.

```sh
python -m scripts.continual.partial_view artifacts/cl1230_partial_view/late.mp4
```

Replace the sample with one or more saved clips from one setup in chronological order. Keep the 152 mm paddle and camera still. Include at least four clear positions during the descent before the low, the rebound peak and the beginning of the next descent. Keep the fall centered over the paddle. The tool estimates from a visible hold first, then tries a curved fit if the hold was missing. Low and peak frame numbers start at zero.

The fit assumes evenly spaced frames. For irregular recordings, add a file beside each clip with the full name plus `.times.txt`, for example `drop.mp4.times.txt`. Use one increasing timestamp per decoded frame in a consistent unit. For a folder called `drop`, put `drop.times.txt` beside the folder. The tool compares the original estimate with the most recent and average observations from earlier clips in this command. It never writes to the player. **Use only with independent knowledge that the paddle was still.** A moving paddle can produce a plausible but incorrect estimate.

## Check the initial lift from recorded commands

For a saved [Desk 65 joint log](#carry-motion-experience-across-saved-recordings), check how much the arm moved in the first five read intervals. This review needs NumPy only. Use a single arm, the same command cadence and at least six readings per activation including a zero reference.

```sh
python -m scripts.continual.opening_replay path/to/export/readings.csv
python -m scripts.continual.opening_replay path/to/later/readings.csv --resume session-1.json
```

The table shows the third read after the start, usually about 100 ms. **Requested** is the preceding target. **Initial** uses the simulation prior. **Adapted** uses the arm response learned from earlier activations and an optional saved arm profile from `offline_ready`, `setup_review` or `arm_profile`. **Similar** uses earlier commands in this file. **Inferred** converts actual encoder readings to approximate lift using the same local geometry. Predictions use the recorded commands up to the preceding read. They do not require knowing the next encoder readings. Use `--json` for individual joints and the first five intervals.

Use a profile from strictly earlier data. This command leaves the file unchanged. The [archived comparison](../../artifacts/cl1239_opening_replay/README.md) found smaller lift error after carrying calibration across attempts. Motion after a reversal and flex at the blade need separate evidence. This review cannot determine contact or authorize an action.

## Compare early movement with simulated practice

For a saved [Desk 65 log](#carry-motion-experience-across-saved-recordings), use the following check to see how closely the first joint readings resemble either of the two actuator responses learned in simulation.

```sh
python -m scripts.continual.response_check path/to/export
```

The two columns cover the first two and five intervals, about 67 and 167 ms. Each shows mean absolute error in degrees per increment and the joint with the largest error. **Different** means the discrepancy exceeded the 95th percentile of [separate simulated practice](../../artifacts/cl1268_varied_response/README.md). **Within sample** can also occur on the real arm. Neither result establishes that the camera, grip or controller is correct. Check cadence means at least one interval differs from 33.3 ms by over 5 ms. Incomplete or undriven windows cannot be assessed. Add `--json` for thresholds and each axis.

Use an existing recording with relative command and measured offsets, starting at rest. Compare like movements across attempts. Review the movement and timestamp data if a joint repeatedly stands out. The check has no hardware access and cannot diagnose a mechanical fault or recommend changing motor settings.

## Check motion after a reversal

Use the same [saved joint log](#carry-motion-experience-across-saved-recordings) to check what the learner can anticipate about 100 ms ahead at 30 Hz. Keep the activations in order and use a single arm per file. Each activation needs four readings for one complete prediction.

```sh
python -m scripts.continual.live_travel path/to/readings.csv
```

The report gives average absolute lift error in mm for changes of direction, recent holds and all complete windows. Lower is better. Compare **online** with **frozen** to check if adapting the simulation forecast helps. Compare with **reset** to check whether carrying experience between attempts helps. **Cold** learns without the simulated follow-through examples. **Still** assumes zero movement. **Table** and **impulse** assume the command stays fixed, with the latter learning how the joints respond as it goes.

Add `--json` for horizon ranges, pitch errors and the number of turns with over 0.5 mm of net movement in the old direction. [The seven recorded examples](../../artifacts/cl1263_live_travel/README.md) gave mixed results. These estimates cover encoder motion near Ready. They cannot establish when a paddle stopped vibrating. This review reads one file and saves no changes.

## Earlier motion-only profiles

The older `setup_review` command below still handles pictures and joint logs with its own motion profile format. Keep using the same command for each saved profile.

Add `--json` for details. Camera suggestions are for human review. Lens, paddle size, occlusion and tilt affect the estimates. Inspect the hand and paddle at both low and high positions. The tool cannot determine synchronization or calibrate the physical setup. [Wider framing helped visibility](../../artifacts/cl1200_frame_fit/README.md) but [did not improve simulated play over angle advice alone](../../artifacts/cl1201_distance_play/README.md).

To keep learning from motion, use two chronological, nonoverlapping folders containing `readings.csv` from the same arm at the same cadence.

```sh
python -m scripts.continual.setup_review path/to/export --save arm-1.json
python -m scripts.continual.setup_review path/to/later --resume arm-1.json --save arm-2.json
```

Use a new output filename each time. The review can import the earlier `arm_profile` format. Continue using `setup_review` for its saved files. They include up to 512 recent movement examples and a fingerprint per activation. Keep them local. No upload occurs. The [replay](../../artifacts/cl1203_setup_review/README.md) showed smaller average errors but missed every abrupt turn during a hold. No live controller reads this memory.

## Check the two views

Use Python 3.12 with NumPy and OpenCV from the repository root. The example is one simulated image per camera. It shows how a wrist view can see the ball while the external detector loses it.

```sh
python -m scripts.continual.held_frame artifacts/cl1189_held_frame/118403-side.png artifacts/cl1189_held_frame/118403-wrist.png
```

[External image](../../artifacts/cl1189_held_frame/118403-side.png) · [Gripper image in camera orientation](../../artifacts/cl1189_held_frame/118403-wrist.png)

For saved pictures of your setup, put each camera's consecutive images in its own folder. Use original 640 × 480 JPEG, PNG or BMP stills ordered by filename. Aim for ten distinct images per folder during the same stationary hold. Keep the gripper view in raw orientation. The check rotates it left once. It expects the orange ball and a dark paddle with a red rim.

```sh
python -m scripts.continual.held_frame path/to/side path/to/wrist
```

| What the report shows | What to check in the pictures |
|---|---|
| Only wrist sees the ball | Look for clipping, occlusion or color changes in the external view. Include the hand above the ball and the entire paddle in the same frame. |
| Negative top margin | The side detector lacks space for its hand edge measurement. Framing needs about 1.3 ball radii above the center. |
| Missing edge or alignment | Inspect the contrast around both sides of the fingers and where the ball appears relative to the paddle. Camera angle can shift the apparent center. |
| Duplicate or unstable pictures | Check for repeated frames and blur. A single still can expose clipping but cannot show stability. |

The two folders have no shared timestamps. Both cameras can show the ball yet disagree during its descent. [Framing results](../../artifacts/cl1189_held_frame/README.md) and [height sensitivity](../../artifacts/cl1188_release_span/README.md) explain why the simulations support no single physical drop height.

**Check framing over the full range of expected hand positions.** In [one simulation](../../artifacts/cl1197_side_aim/README.md), giving the side camera more room above the hand recovered 11 of 13 missed starts while keeping all drop heights. It also increased rapid measured turns. The useful check is whether the view contains the entire paddle and the space above the fingers at the same time. Five degrees was a simulated intervention on four specific setups. It is not a calibrated setting for your camera. [Per-drop help](../../artifacts/cl1190_hand_prompt/README.md) changed the flight itself.

## Check what the camera learned from earlier drops

With a saved [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) format `optical.csv`, run the following from the repository root. No motor log or connected devices are needed.

```sh
python -m scripts.continual.rise_review path/to/export
```

Use one installation per file, ordered by attempt with distinct IDs. Required columns are `id,read_ms,frame_ms,gap_r,dx_r`. Each attempt has a read at zero. Frame times increase, read times never go backward, and the frame must already be available at the read. Distances are measured in held ball radii. Leave missing coordinates empty. The tool accepts a folder or a CSV file. Add `--json` for individual forecasts and times.

- **Frozen** predicts the time between two visible lows from the first rise using simulated bounce experience. **Adjusted** incorporates errors from earlier completed intervals in this file. The review starts fresh each invocation. **Observed** comes from a later image. A dash means evidence was missing or excluded.
- **No descent** means the opening fall could not be measured from activation. **Missing low** or **late low** suggests checking for occlusion around the first rebound. **In window** means only that the first low passes an approximate timing check. The tool assumes a 20 mm radius and Earth gravity. It may exclude usable lessons.
- The [recorded comparison](../../artifacts/cl1212_image_interval/README.md) reduced average timing error on seven later attempts from 62 to 34 ms. The first estimate missed by 99 ms. The [missing-frame test](../../artifacts/cl1213_camera_phase/README.md) explains when the review skips learning. An image low can occur after contact. These numbers cannot tell you when to move the arm.

## Review a recorded attempt

Use a folder containing [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) format `optical.csv` and `readings.csv`. These commands support `--json` and use the published recordings if the folder argument is omitted and the Git objects exist locally.

```sh
python -m scripts.continual.low_pose path/to/export
python -m scripts.continual.camera_margin path/to/export --lag-ms 40
```

- [Pitch motion](../../artifacts/cl1187_low_pose/README.md) estimates how much the joints moved when the ball looked closest to the face. The target can be several degrees ahead of the arm. Check how much the estimates change under different assumed camera delays.
- [Response time](../../artifacts/cl1162_camera_margin/README.md) asks whether the next visible low left enough time to repeat the initial 5 mm lift. A negative number means a shortfall under those assumptions.
- A question mark means missing evidence. A visible low cannot confirm contact. The published logs cover activations only. They cannot tell us how many releases the arm missed entirely.

## Compare recorded and simulated motion

[View the shoulder plots from the real recordings](../../artifacts/cl1208_arm_match/README.md) or [download the complete Desk 65 report](https://github.com/rruhland/Fly-Connectome/raw/refs/heads/table-tennis/artifacts/cl1208_arm_match/desk65.html) and open it locally. Expand each activation to see the commanded, recorded and simulated motions. Purple dots are one-read forecasts from the latest encoder position. Red circles mark abrupt measured turns.

To build a report from one local `readings.csv`, use the same installation as the folder review. Use a new filename for the output. The report includes recorded movements, stays local and has no network dependencies.

```sh
python -m scripts.continual.arm_match path/to/readings.csv --history 10 --html review.html
```

Replace 10 with the number of earlier activations to learn from before comparing. Leave at least one for evaluation. Omit `--history` to score from the first activation. This replay starts with the table-derived prior each time and leaves saved profiles unchanged. It supports `--json`.

- **Does experience help?** Compare the next-read error to freezing all learning after the earlier activations, beginning at the split, restarting each time, and omitting similar movement corrections. The comparisons use the same measurements. Without earlier activations, carrying and beginning at the split are identical.
- **Does the simulated motion match?** The nominal simulator starts at rest and replays the exact target sequence at 30 Hz using the Desk 65 response. Its trace is aligned by read index, even when actual read intervals vary. Use the recorded cadence and [CSV format](#carry-motion-experience-across-saved-recordings) to judge whether the comparison is relevant. This is an accumulated position estimate. It can diverge even if next-read prediction is accurate.
- **Check the turns on holds.** On the eight later published activations, the arm reversed abruptly three times with targets unchanged. The nominal replay and carried predictor both missed all three. The recordings cover three pitch joints and cannot show paddle flex, motion between samples or what happened after recording stopped.

## Carry motion experience across saved recordings

For the smaller linear profile without recent examples, use two chronological, nonoverlapping Desk 65 `readings.csv` exports from the same arm and cadence. A profile stores 24 coefficients, their covariance, update counts and a fingerprint per activation. Keep the exports and profiles local. The examples assume a new destination filename each time.

```sh
python -m scripts.continual.arm_profile earlier/readings.csv --save arm-1.json
python -m scripts.continual.arm_profile later/readings.csv --resume arm-1.json --save arm-2.json
python -m scripts.continual.profile_turns later/readings.csv --resume arm-1.json
```

The last command replays the later file from the **earlier** profile and leaves both profiles unchanged. All commands support `--json`. The model predicts the next encoder change before incorporating it. It clears the command buffer between activations and carries the learned response. Without `--resume` it starts from the varied simulated response fit on table commands. No live player reads the saved file.

- Supply contiguous rows per `id`. Each block starts at zero relative `read_ms` with all three encoder offsets zero. Each row gives the current reading followed by the commanded target. Use degree columns `enc_shoulder_deg`, `enc_elbow_deg`, `enc_wrist_deg` and the same names with `cmd_` in place of `enc_`. Preserve repeated commands and intervals without writes.
- The model uses exchanges as its clock. The published recordings are near 33 ms per read. Check the median interval and keep separate profiles if the cadence or arm changes. Exact whole-activation repeats are rejected even after renaming an ID. Partial overlaps are not detected.
- A turn is two consecutive opposite movements of at least two encoder counts each after rounding. A missed turn while all targets stayed fixed can reveal settling motion hidden by the commanded pose. A quiet report cannot establish stillness. The logs end near the last writes.

[Saved profile results](../../artifacts/cl1194_arm_profile/README.md) show better early forecasts from prior recordings. [Reversal results](../../artifacts/cl1195_profile_turns/README.md) show misses on five of six abrupt shoulder turns including all three on unchanged targets.

## Check how visual experience carries across drops

For a saved Desk 65 format `optical.csv` from one camera setup in chronological order, run the following from the repository root.

```sh
python -m scripts.continual.camera_future path/to/export/optical.csv
```

This review needs Python and NumPy only. It makes a prediction after three usable consecutive side marks. The prediction is due 100 ms later by host frame stamp. Only later delivered marks within 20 ms of that time can teach the predictor. Each row reports mean absolute lateral and vertical error in held ball radii. Lower values are better. **Linear** extrapolates the current track. **Frozen** adds a correction learned from simulation. **Online** continues learning that correction from your earlier readings in the same file. The prior column counts earlier lessons. No experience is written to disk. Add `--json` for the graded predictions and their read times.

Use the scored and issued counts together. A lost track can leave the most important moments unscored. These are predictions of apparent image position. Camera latency, tilt and paddle motion can move the visible low away from physical contact. The review never connects to devices. Start a new invocation for a different setup. [Saved recordings](../../artifacts/cl1255_camera_future/README.md) showed improved later predictions and [switching setups](../../artifacts/cl1256_camera_return/README.md) showed that the learned correction can carry over poorly.
