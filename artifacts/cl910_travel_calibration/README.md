# CL910 · A slower practice bank helped under load, but past travel alone was misleading

[Protocol](PROTOCOL.md) · [Native experiment](../../scripts/continual/travel_calibration.py) · [Analysis](../../scripts/continual/travel_calibration_score.py) · [Results](results.json) · [Tests](../../tests/test_travel_calibration.py)

An independent review suggested testing which joint speeds apply when the arm changes. CL907 learned a travel prior from practice. CL909 keeps that prior fixed. Here we generated a second bank by scaling the CL907 empirical limits to 70%. Use the same 277 CL908 unaugmented forecast inputs for each bank. Reissue each on stock and with 70% gain, damping and force bounds on the five simulated drive axes. Only isolated simulation branches changed. The same command sequence must return legally at nominal and ±1 mm to count as stable.

Each approach supplies the requested and observed joint displacements after four, eight and twelve cycles. For each movement bank and setting, fit the mean tracking deficit divided by requested displacement norm plus .01 rad. The nearest mean identifies the drive setting for the next decision. Use the first eight launch groups of CL510 for fitting, totaling 34 approaches. Evaluate the remaining 59 in game order, four launch groups per setting, then invert the order of conditions. At each of the 118 decisions the test harness selects the response for the chosen movement under the active setting. Earlier outcomes cannot alter the recorded arrivals. These are paired decisions on 16 launches per order, not independent games.

| Selector | Legal | Stable | Stock legal | Weaker legal | Restored legal / 37 |
|---|---:|---:|---:|---:|---:|
| Stock bank | 76 | 63 | 48 | 28 | 30 |
| Slower bank | 71 | 57 | 38 | 33 | 24 |
| Supplied setting | 81 | 69 | 48 | 33 | 30 |
| Reset at each game | 76 | 64 | 46 | 30 | 29 |
| Carry | 75 | 65 | 46 | 29 | 29 |

The supplied setting gained five legal and six stable over the stronger fixed comparison. The signal to identify that setting remained weak. Carry recognized 80 of 118 observed responses and used the matching bank on 78 decisions. It lost one legal return versus reset. No case for carrying this statistic into live play. See [CL912](../cl912_onset_model/README.md) for the command-conditioned test. All stock sparse controls matched CL908 on nominal and three-height results. Perturbations were checked only after nominal success. Remaining failures count as unstable. Recorded CPU 95.83 seconds.

Run `python -m scripts.continual.native_batch travel_calibration 0 1 2 3` then `python -m scripts.continual.travel_calibration_score` in the CL907 environment.
