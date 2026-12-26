# CL1520 · When can paddle movement reveal the camera clock?

**By the next drop in three of four rooms under each schedule. Too late for the first return.** In [CL1514](../cl1514_setup_lesson/README.md) the side camera saw less than .07 pixels of vertical travel range on each opening before simulation time zero. No moving six-frame window completed by first contact, or even 100 ms before the second, in any of the eight openings. A camera viewing a stationary scene under steady light can sample it at either set of times with identical pixels. The current Ready path cannot be assumed to supply this calibration.

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/cadence_transfer.py) · [Scoring](../../scripts/continual/cadence_transfer_score.py) · [Results](results.json.gz) · [Offline reader](../../scripts/continual/cadence_transfer_review.py) · [Tests](../../tests/test_cadence_transfer.py)

## What is observable

The earlier [arm software](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/cameras.py#L188-L213) asks for 30 fps and takes a host timestamp after DirectShow returns each image. The [return routine](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py#L119-L155) reads the feed while returning home and reacquires the view afterward. Those images could contain movement. The public Desk 65 extract lacks the absolute paddle centers and a continuous return-home image trace. Its face flag and ball-to-face gap cannot isolate optical paddle travel. A real comparison requires per-frame centers during normal motion, frame sequence including losses, availability, and an independent sensor-time reference with known relation to integration. A host completion stamp alone cannot verify either clock. Neither exposure age nor wrist synchronization follows from this comparison.

Use only the side image's vertical paddle center, ignoring the ball. Find a 48 ms interval bracketed by two 32 ms intervals on each side. Both active simulations supplied identical stamp patterns while changing the physical times of exposure. Two nearby displacements in the same direction averaging over a pixel qualify the event. The outer two reduce the error caused by smooth changes in acceleration. Compare central travel under equal vs 1.5 times longer central exposure spacing. This local fit assumes cubic position and tolerates flexible motion to that order. Compare with simply averaging the adjacent steps. Count a vote only after receiving the last frame. Tied or missing evidence gives no decision. Keep one majority per stream across offers.

| CL1514 opening | First evidence received, ms | Second contact, ms | End decision |
|---|---:|---:|---|
| 142001 | 467 | 458 | Both correct |
| 142010 | 733 | 445 | Both correct |
| 142019 | — | 410 | Both unresolved |
| 142028 | 433 | 487 | Both correct |

Times share the simulation origin, independent of activation. No ballistic, joint or contact data enter the estimates. Only 142028 had evidence before second contact, with 54 ms left. Using just the simpler average lost the uniform decision on 142001. Always choosing either schedule would score four of the eight assigned openings. These reuse starts and observations inspected during development. Whole-offer inference is distinct from affecting play.

The second offers alone gave two correct, one wrong and one unresolved per schedule. Carrying the earlier votes through both offers ended correct on four stamp-locked and three uniform histories, with one uniform tie. All eight ensuing held cases supplied zero moving votes. No new active play or controller updates here.

## Does a longer pre-drop movement suffice?

In [CL1024](../cl1024_body_clock/README.md) the arm already performed a separate empty calibration motion. Mark the middle of an ordinary six-frame interval as long in a separate control to simulate delivery jitter with essentially regular exposures. These mock windows and the genuinely long windows use different subsets of the same images. The experiment includes 12 setups and two exposure histories each per panel, retaining the original jitter. A larger camera interval can genuinely coincide with larger arm travel.

| Empty motion | Eligible / 24 | Median first evidence | Cubic correct / wrong / unresolved | Simple correct |
|---|---:|---:|---:|---:|
| Earlier, genuine | 22 | 850 ms | 15 / 4 / 5 | 20 |
| Earlier, mock | 20 | 888 ms | 19 / 1 / 4 | 18 |
| Later, genuine | 22 | 872 ms | 20 / 2 / 2 | 20 |
| Later, mock | 24 | 955 ms | 24 / 0 / 0 | 23 |

On genuine intervals the cubic fit got 21/24 flexible and 14/24 rigid, including abstentions as failures. On mock intervals it got 22/24 flexible and 21/24 rigid. The earlier genuine comparison loses the 75% screen and one correct first vote. The effect is too inconsistent to replace the simple control. These numbers depend on a supplied movement and frame timing. Keep this as a diagnostic only.

## Replay and review

Run from the repository root. No simulator or device is required.

```sh
.venv/bin/python -m scripts.continual.cadence_transfer_score
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_cadence_transfer.py
.venv/bin/python -m scripts.continual.cadence_transfer_review artifacts/cl1280_paddle_future/sample-{1,2}.json
```

The last command takes one or more existing numeric Ready v3 files with side marks. Each file is scored independently. It only reads the side face's vertical pixel coordinate on completed exchanges. An absent mark interrupts a window. Times refer to the control read when the final frame became available, relative to activation if present. The first synthetic example gives no decision and the second supplies one vote after 833 ms. Neither file is a physical recording. Results go to stdout. Do not use these votes as a camera delay setting, readiness check or release gate.

Scoring, verification, example and seven tests used about 1.5 CPU seconds excluding exploratory inspection. No camera, device, launcher, settings or safety changes.
