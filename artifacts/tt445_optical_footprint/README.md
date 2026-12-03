# Learning where a shot passes across the paddle face

The arm can measure a missed or successful shot in two dimensions on its own moving paddle. The ball position comes from the two playing cameras. Encoders and the earlier TT395 visually calibrated body map estimate the moving paddle center and normal. Consecutive incoming observations yield the closest relative position across the face. The map originally learned its paddle geometry with passive optical fiducials on calibration replays. The playing arm uses the ordinary unmarked scene.

On 167 measurable approaches from 43 earlier launches, the observed median face radius was **44 mm on legal returns and 72 mm on unsuccessful deliveries**. Across the 159 touches with a native contact location the optical estimate had correlation **0.970** with native radial distance. Native contact coordinates contributed only to this audit. The nominal forecast and signed joint-effect fit use public measurements and actual score outcomes. [Inputs, model and measurement definitions](../../scripts/experimental/tt445_optical_footprint.py) · [Calibration evidence](calibration.json)

The direct learner estimates the likely footprint of its existing G5 motion and how yaw and elbow changes affect it at a similar observed posture. Seventy-one actual matched motor contrasts from twelve source releases teach the action effects. Each approach with a forecast outside the ordinary spread of paid experience can receive a bounded joint correction toward the empirical paid-contact region. The actuator recomputes joint rates at every control tick. The experiment reused past games, including earlier assessment tapes, as training data and then assigned sixteen entirely different full-game starts. The fitted guide is frozen during these sixteen games. [Measured training examples](observations.json.gz) · [Opponent assignments](protocol.json)

| Sixteen new complete central games | G5 | Footprint learner |
|---|---:|---:|
| Legal arm returns | 44 | 39 |
| Median | 1.5 | 1.5 |
| Zero-return games | 7 | 5 |
| Games with at least five returns | 3 | 2 |

Two actual opening misses became legal returns. Neither drew another legal powered reply. One longer point fell from eleven to four. All three different-score games were independently reissued in both roles and every command, native event and placement matched the initial runs. On 11106 the optical face radius improved from 81 to 57 mm. On 3538 it stayed near 40 mm. On 10194 the second stroke already paid and moving it from 48 to 31 mm changed the subsequent physical rally. A more centered contact alone gives an incomplete account of return quality. [Whole-game receipts](games.json.gz) · [Independent replay and outgoing-flight measurements](changed-replays.json)

The forecast at the early cue had 43 mm leave-release-out RMS error. A later reading around inward depth −1.14 m cut error to 26 mm, with a median 6.9 control clocks remaining until observed native contact. At −1.30 m error fell to 18 mm with about four clocks left. The original mean-only estimate was 49 mm. These later readings were an analysis of earlier recorded approaches after the full player was specified. They motivate a later closed-loop correction trained on actual remaining body authority and valued by both contact and outgoing play. The early footprint controller did not earn deployment as a stronger rally policy. [Forecast timing](forecast-timing.json)
