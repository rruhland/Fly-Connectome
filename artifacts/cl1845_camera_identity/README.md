# CL1845 · Can a wrist camera recognize the same ball on its way up?

**Keep this check offline.** Learning from the incoming ball reduced the
typical disagreement between views. Only six of thirteen previously flagged
rises survived. In two other cases the check rejected the original pair and
accepted a pair shifted by a full ball radius. The smallest relative timing
shift that could overturn a retained flag ranged from **0.42 to 3.81 ms**.

[Download the local timing reader](ready-camera-timing.zip) · [Quick start](START.md)

[Protocol](PROTOCOL.md) · [Timing follow-up](TIMING.md) · [Numeric results](results.json.gz) · [Local reader](../../scripts/continual/camera_identity_log.py)

![Signed side discrepancy on seven recorded and sixteen simulated drops, and timing margins for six simulated flags](timing.svg)

## What the actual camera records suggest

The [public Desk 65 records](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv)
include side offsets from the moving face, apparent size and wrist visibility.
Seven of eight activations had unusually large marks in the first 150 ms.
Six of these seven have wrist flags at all four required observations. None
has the individual wrist centers or timestamps needed to test the wrist model.

The side view alone exposes a mismatch. Project the last two approach
positions forward until the gap to the face reaches 1.3 held ball radii,
the nominal 26 mm desk offset. Project the next two positions back to the
same time. Positive vertical discrepancy means the returning arc sits
above the expected gap. Both arcs assume gravity and constant face velocity.
This approximation can fail during a blade reversal or a blurred exposure.

| Source | Crossings | Positive discrepancy | Median signed vertical | Median absolute horizontal | Median gap where arcs meet |
|---|---:|---:|---:|---:|---:|
| Desk 65 | 7/7 | 7/7 | +.673 | .198 | 1.773 |
| Simulated, second enlargement imposed | 16/18 | 3/16 | −.439 | .026 | 1.073 |
| Of these, prior rise flags | 13/13 | 2/13 | −.454 | .050 | 1.018 |

The last column uses the [follow-up](TIMING.md) intersection of both arcs,
without assuming a 1.3-radius meeting height. It uses all windows, including
two simulated cases already rising on the approach pair. The intersection
fell between the two inner observations in 7/7, 17/18 and 13/13 windows.
All seven simulated discrepancies with the first returning exposure wholly
after the collision and a usable crossing were negative. The real exposure
timing is unknown. Five real interruptions had two enlarged marks and
two had one. All simulated comparisons above impose a second enlargement.

On Desk, side continuity within half a radius on each axis held on **51
and 54**. Moving both return centers down one held radius instead passed
on **52, 55, 57 and 58**. The three other directions passed zero times.
This is a coordinate perturbation on fixed records. No independently
verified physical contact, identity or absolute scale is available.
Before using this geometry in a motor, investigate why near-face gaps,
image timing and face motion differ between recordings and simulation.

## What the wrist adds on the same drop

Reconstruct the [CL1836 flags](../cl1836_ready_phase_audit/README.md)
on the original 68 simulated offers from [CL1813](../cl1813_repeat_land/README.md)
and [CL1824](../cl1824_time_play/README.md). Of 67 activations, 18 had an
early enlarged mark. The original single interruption yielded four flags,
one retained by the learned check. Making just the next radius large moved
the comparison one image later. Keep the centers and flight packets.
These numeric exports inherit CL1836's synthesized processing and relay
fields, earlier bounce practice and historical images.

Learn how much the ball-to-face gap shrank per downward wrist pixel
between the two incoming marks. Use the actual two clock readings for
each observation. Evaluate the side gap at the wrist stamps. To allow
for changing perspective, multiply the measured slope by the first
incoming wrist radius divided by the query radius. The estimate assumes
that the image follows the same projected line on the way back. It can
fail if the camera turns, the path changes, the radius is distorted or
the centers are wrong. No prior drops, pose fit or collision labels
enter this estimate.

For each original flag require horizontal continuity from the side arcs
and a vertical discrepancy under half a radius. The wrist versions average
the two signed vertical discrepancies on return. The fixed scale uses
one held side radius per wrist radius at the last incoming observation.
The exchanged control cyclically replaces the learned slope within a
panel, a retrospective comparison only. Two previously flagged rises
reused a wrist mark during descent, leaving 11 matched residuals.

| Extra check | Mean absolute vertical discrepancy on 11 | Flags kept / 13 | Both shifted / 72 | First only / 72 | Second only / 72 |
|---|---:|---:|---:|---:|---:|
| None | — | 13 | 44 | 47 | 43 |
| Side continuity | .753 | 7 | 4 | 0 | 17 |
| Fixed scale | .631 | 4 | 3 | 9 | 8 |
| Current descent | **.548** | **6** | **2** | 9 | 11 |
| Assume simultaneous | 1.228 | 2 | 4 | 3 | 3 |
| Another descent | .921 | 3 | 4 | 8 | 8 |
| Match wrist 10 ms earlier | 1.329 | 1 | 6 | 2 | 4 |
| Match wrist 10 ms later | 1.291 | 2 | 3 | 4 | 3 |

Mean error still improved after omitting the best gain against each
comparator, by just .013 radii against fixed scaling. This measures
consistency, with no independent label for the true vertical position.
The half-radius window guarantees that a common one-radius shift and
its original cannot both pass on the same axis. On 181324 it preferred
the downward shift. On 182413 it preferred the upward shift, leaving
only .004 radii disagreement. Shifting just the last enlarged center
passed five of 72 times. Rotating the side view by ±8° kept six flags
each. Rotating the wrist by −8° or +8° kept six or five.

## Is there time to act?

Six retained flags left 123–170 ms to the next simulated contact,
median 143 ms. All thirteen prior flags already had at least 100 ms.
Four of eight prior flags on first attempts survived, counting initial
CL1813 attempts and independent CL1824 starts. Four of the six first
return exposures straddled the initial collision. Three confirmations
came after the estimated apex. The next observed gap was available on
all thirteen original flags. Projecting the rising pair to that next
image at its recorded timestamp gave mean absolute errors of .266 radii on thirteen and .206 on
the retained six. The differing subsets preclude credit for a better
forecast. On the seven Desk windows this error was .355 radii.

With exposures and delivery held fixed, a common relative clock shift
changes each computed vertical discrepancy linearly because both side
arcs share the same curvature. The analytic derivative matched the
±10 ms results. No original flag survived both directions. The median
distance to the closest decision boundary was **2.36 ms**. This measures
sensitivity of an offline diagnostic. It cannot estimate physical latency
or justify changing sampling, expiry, commands, limits or stops.

## Local review and reproduction

The [standalone ZIP](ready-camera-timing.zip) includes two synthetic
examples and a Python 3.10+ standard-library reader. Extract it and
run `python -B -E -S review.py --text examples/aligned.json` in the
extracted folder. The earlier rise flag appears on both examples.
Only the aligned example has a timing margin, about 3.34 ms. The
second shows that upward motion can coincide with a position mismatch.

With a full, existing Ready v3 desk JSON file, the optional offline
[reader](../../scripts/continual/camera_identity_log.py) reports candidate
windows, discrepancies in held radii, apparent intersections and model
timing margins. A null means that evidence was unavailable or a prerequisite
failed. It reads a single file locally and prints numeric results and
fixed messages. No hardware or write interface. From the repository root
run `.venv/bin/python -B -m scripts.continual.camera_identity_log --text /path/to/drop.json`.

[Model](../../scripts/continual/camera_identity.py) · [Scorer](../../scripts/continual/camera_identity_score.py) ·
[Figure](../../scripts/continual/camera_identity_plot.py) · [Packaging](../../scripts/continual/camera_identity_bundle.py) · [Tests](../../tests/test_camera_identity.py) ·
[Checksums](files.sha256) · [CPU](cost.json)

Use Python 3.12 and pytest with the archived Git object available.
The scorer verifies 78 input hashes via the reproduced output. To
regenerate in a separate copy with the results, ZIP and figure absent,
add `--record` to the three study module commands. From the repository root run

```sh
sha256sum --quiet --check artifacts/cl1845_camera_identity/files.sha256
.venv/bin/python -B -m scripts.continual.camera_identity_score
.venv/bin/python -B -m scripts.continual.camera_identity_plot
.venv/bin/python -B -m scripts.continual.camera_identity_bundle
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_camera_identity.py tests/test_ready_phase_audit.py
```

18 new and 25 related tests passed. Two smoke tests ran the ZIP
contents in a temporary directory with environment variables for Python
and site packages disabled. The final build, verification and tests
used 6.02 CPU seconds on one worker. No simulator, launcher,
player or hardware changes. No sealed, qualification or physical trials.
