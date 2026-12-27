# CL1646 · Learning when the next image is due

[Protocol](PROTOCOL.md) · [Timing estimator](../../scripts/continual/receipt_cadence.py) · [Chronological evaluation](../../scripts/continual/receipt_cadence_score.py) · [Results](results.json) · [Individual forecasts](forecasts.json.gz) · [Tests](../../tests/test_receipt_cadence.py)

**Retain the stricter brake.** Learning the side camera's timing from previous attempts predicted more useful reads on the later public Desk records than planning for the longest interval. It retained **zero of 18** useful paired opportunities on the first recording. It missed sudden changes of timing and would still have favored all three [CL1642](../cl1642_flicker_play/README.md) large movements immediately before a stop. No action, permission or expiry changed in this diagnostic.

## What the observer can learn while waiting

[CL1514](../cl1514_setup_lesson/README.md) found intervals of about 32 and 48 ms between side image timestamps. Longer intervals recurred about every 12–13 frames in the published recordings. [CL857](../cl857_host_delivery/README.md) estimated which exchange consumed an image once its timestamp was known. Here the observer has to forecast delivery **before the next image arrives**.

On each read, update the estimates from newly delivered side stamps. Clear absolute times, the last long interval's location and the read clock at each recording boundary. Carry the following statistics only within the same session.

* Track the largest short and long stamp intervals, split at 40 ms, with a 48 ms minimum for the long estimate. Count observed frame spacings between long intervals. Use the short estimate only after at least two spacings, when their range spans at most one frame and the next frame precedes the earliest repeat. Otherwise use the long estimate.
* For each image delivered after a known previous read, the effective host allowance must exceed previous read minus stamp and be at most current read minus stamp under a fixed cutoff model. Use the smallest upper bound, raised if necessary to the largest lower bound. Record contradictions. Withhold the forecast until an upper bound is available.
* Favor a next delivery if the age of the latest stamp plus one nominal 30 Hz interval covers the forecast gap and host allowance. Both estimates describe host receipts. Neither measures exposure age. The estimator sees only read and frame timestamps. Classify the outcome on the actual following read. Empty next reads count as failures. Exclude final reads without follow-up.

Compare against favoring every eligible read, always using the longer interval with the same learned allowance, clearing all statistics each attempt, shifting the learned cycle by half its minimum spacing, and starting cold with estimates frozen after ten stamps. The last control continues tracking cycle position. These are conditional predictions on fixed histories. No forecast extends a command or creates a missing velocity.

## Eight published Desk 65 activations

Use [the public CSVs](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) in chronological order. Use the available negative-time stamps to locate the cycle. Estimate host bounds only over completed reads. A [CL1641 apparent pair](../cl1641_velocity_return/README.md) requires a side receipt at most 68 ms old with a ball, face and wrist mark. A good outcome is any reconstructed optical point on the following completed read. Wrist timestamps, velocity and complete Ready histories are unavailable. These records were inspected during development, including a preliminary fixed-timing comparison. Later attempts are a chronological check.

Counts show **useful retained / favored empty read / favored frame without a point**. Four initial and one later proxy pairs lack a following read. The first row gives all observed opportunities with follow-up.

| Forecast at apparent pair | IDs 51–54 | IDs 55–58 | Later useful lost |
|---|---:|---:|---:|
| Every pair | 71 / 3 / 3 | 54 / 3 / 1 | 0 |
| Long interval only | 16 / 0 / 0 | 17 / 0 / 0 | 37 |
| Learned, carried | 45 / 1 / 3 | 37 / 0 / 1 | 17 |
| Reset each attempt | 8 / 0 / 1 | 4 / 0 / 0 | 50 |
| Shifted cycle | 42 / 2 / 3 | 35 / 1 / 1 | 19 |
| Freeze after ten stamps | 8 / 0 / 0 | 4 / 0 / 0 | 50 |

The public records start just two or three side frames before activation. On 51, the smallest observed host upper bound was 17.81 ms. At the end of 54 it was 5.31 ms. By 56 a lower bound of 4.72 ms exceeded the smallest upper bound of 4.53 ms. A single cutoff is inconsistent on 55 of the last 91 nonempty reads. The forecast cannot supply a safety guarantee.

At 566.51 ms on 52, the next long interval came sooner than the previous spacing suggested. The forecast favored a delivery but the next read was empty. On 55–58 it rejected all three empty next reads following apparent pairs. It still favored a missing point on 58 at 666.21 ms. Of the 25 useful opportunities within the first ten delivered stamps on those later attempts, carry retained nine, long-only seven and reset one. After ten stamps, carry retained 28 of 29 and long-only ten. This does not establish first-drop readiness.

## Would this protect the interruption cases?

Use the complete [CL1641](../cl1641_velocity_return/README.md) rosters, resetting between panels and installations. Reconstruct each precursor to expiry with the same detected marks. Also check the paired player in [CL1642](../cl1642_flicker_play/README.md). Keep separate the observation edits masking one preceding center on a fixed trajectory and the previously recorded active trials with detector interruptions. No extra masking here. Count a useful result only when the next exchange supplies velocity. Large means a recorded change above four pitch counts. In each cell the order is **useful retained / favored empty read / favored delivery without velocity**.

| Forecast | Natural pairs | All single omissions | Large single omissions | Large CL1642 pairs |
|---|---:|---:|---:|---:|
| Every pair | 12 / 0 / 0 | 1,173 / 10 / 34 | 691 / 7 / 9 | 2 / 0 / 3 |
| Long interval only | 10 / 0 / 0 | 980 / 0 / 26 | 573 / 0 / 6 | 2 / 0 / 3 |
| Learned, carried | 10 / 0 / 0 | 1,054 / 0 / 30 | 611 / 0 / 8 | 2 / 0 / 3 |
| Reset each attempt | 6 / 0 / 0 | 860 / 0 / 25 | 460 / 0 / 5 | 0 / 0 / 2 |
| Shifted cycle | 10 / 0 / 0 | 1,052 / 0 / 30 | 611 / 0 / 8 | 2 / 0 / 3 |
| Freeze after ten stamps | 4 / 0 / 0 | 547 / 0 / 10 | 326 / 0 / 4 | 0 / 0 / 2 |

Both displaced natural recoveries came from the same launch, 142013, under two surfaces. The learned observer lost 80 of 691 recoveries in the large single-omission subset. It avoided all seven empty exchanges but only one of nine unsuccessful deliveries. Shifting the cycle gave identical aggregate scores on this subset. In 164203 and 164231 the next read delivered one side frame without a ball center. In 164211 it delivered two side frames. The first lacked a center and only the second supplied one, leaving no consecutive positions for a velocity. Even perfect prediction of camera delivery cannot resolve that failure. These positions overlap within histories, and repeated launch seeds across panels limit independent evidence.

## What happens after a timing change?

For each of eight starting phases, learn on 120 synthetic intervals with a long one every twelfth frame, then reuse that memory or start fresh. Change only the second attempt. Shuffling preserves the interval counts. The host change raises the simulated allowance from 5 to 12 ms. Score only the next delivery, with no ball or arm. Counts are **deliveries retained / empty next reads favored**. Each column excludes eight final reads.

| Second attempt | Every delivery opportunity | Long only | Learned, carried | Reset | Shifted cycle |
|---|---:|---:|---:|---:|---:|
| Same cadence | 880 / 40 | 220 / 0 | 814 / 0 | 664 / 0 | 760 / 36 |
| Long every eighth | 873 / 53 | 482 / 0 | 512 / 3 | 750 / 0 | 507 / 3 |
| Permuted intervals | 886 / 37 | 524 / 0 | 545 / 3 | 508 / 1 | 546 / 3 |
| Greater host allowance | 900 / 30 | 420 / 0 | 852 / 0 | 675 / 0 | 816 / 27 |

On an unchanged camera, carrying the cycle retained 150 additional deliveries over reset. After the change to every eighth frame, all three failures occurred on the 16th stamp, before the observer could see a second long gap establishing the new spacing. Once the old and new spacings disagree, the cumulative range prevents further use of the short interval. Reset then retained 238 more deliveries. The transfer and interruption requirements fail. Stop this approach for braking.

## Reproduce

From the repository root, with the Git object at `aa3cc1bef6b0` available, run

```sh
sha256sum -c artifacts/cl1646_receipt_cadence/SHA256SUMS
python -B -m scripts.continual.receipt_cadence_score
python -B -m pytest -p no:cacheprovider -q tests/test_receipt_cadence.py
```

The scorer verifies earlier inputs, checks new receipts against the [CL1641 archive](../cl1641_velocity_return/results.json.gz), reconstructs the CL1642 paired cues, and compares all saved forecasts and summaries. Recorded cost 2.46 CPU seconds. Eight tests cover chronology, clock origin, controls, memory and full score reconstruction.
