# CL1540 · Recognizing the arm at Ready left the opening unchanged

[Protocol](PROTOCOL.md) · [Response memory and active simulation](../../scripts/continual/recall_at_rest.py) · [Selection](../../scripts/continual/recall_at_rest.cjs) · [Replay and scoring](../../scripts/continual/recall_at_rest_score.py) · [Results](results.json) · [Tests](../../tests/test_recall_at_rest.py)

**The first inactive reading retrieved the right prior movement on every first return. Every powered score tied the frozen player.** All first commands were identical. The recalled response changed the second or third command and the second contact on every return. It gained one powered hit against the pooled estimate under one camera clock. Keep the existing player.

## What the arm could use in time

[CL1536](../cl1536_distinct_arms/README.md) waited for movement to distinguish earlier responses. Here start from the four first [CL1530](../cl1530_stopping_play/README.md) guard movements in order, one per simulated arm. On each, update a fresh copy of the table response from the applied pitch increments and subsequent quantized encoder changes. Keep the sums of the first three coefficients for shoulder, elbow and wrist. A pooled copy learns from all four movements in order. Frozen keeps the table estimate. The trained bounce motor, braking interval and active camera feedback are common to all three.

At the first inactive read, take the three commanded pitch references and their differences from the three encoders, in counts. Retrieve the nearest stored six values by squared distance. Each arm's first reference alone was already distinct at 6, −5, −14 and 4 counts. All four complete keys matched exactly at each first return. This small test cannot distinguish remembering a pose from identifying an actuator. A different mechanism behind the same Ready reference and resting offsets would present the same key.

Each new session branches from the same four previous movements. Three arms have intervening experience on another arm, the last has none. Start a fresh optical history. Reverse gentle versus inward release style, change restitution from .62 to .69, restore style and .62 on the next drop, then offer a held control. Mechanical return to Ready and optical updates continue within each session. Keep body estimates fixed after the four lessons to isolate their effects. This compares prior experience on four familiar installations with fresh releases. It does not evaluate acquiring bounce from scratch or returning to table play. Clocks use the same launches and separate matched practice histories.

## What changed in the movement

All players issued seven positive counts on each pitch joint at the first action, the maximum initial increment. The first different command came one read later on 154001, 154010 and 154019, two reads later on 154028, against both controls under both clocks. The first different measured arm sample followed one read after that. All first contact records matched exactly. All second contact records differed. Before the first command difference, optics and encoders agreed on each matched first return.

A separate calculation held the first public input fixed and evaluated all four stored estimates. Only the third arm's estimate applied to the first arm would have changed an opening, by one shoulder count. Over the full bounded response input, the opening could vary on three starts per clock. On 154028 even the extremes gave seven counts throughout the first step. The active opening heads have identical weights and each joint depends monotonically on its own response at a fixed prefix, so the endpoints bound all intermediate responses. The saved ranges stop at the first possible difference. No substituted movement was used to score a hit.

## Active outcomes

| Clock | Memory | First after interruption | Most recent arm | Next four | Total hits / pairs | Rapid issued / measured | Measured speed °/s | Measured jerk / speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | Nearest | 3 | 2 | 4 | 9 / 1 | 32 / 16 | 16.03 | 599 |
| Uniform | Pooled | 3 | 2 | 4 | 9 / 1 | 30 / 8 | 16.25 | 597 |
| Uniform | Frozen | 3 | 2 | 4 | 9 / 1 | 38 / 15 | 16.60 | 579 |
| Locked | Nearest | 4 | 2 | 4 | 10 / 2 | 26 / 11 | 16.24 | 560 |
| Locked | Pooled | 3 | 2 | 4 | 9 / 1 | 37 / 11 | 16.12 | 583 |
| Locked | Frozen | 4 | 2 | 4 | 10 / 2 | 45 / 14 | 16.60 | 583 |

Count consecutive hits from the second contact with upward paddle speed above 50 mm/s and rise at least 45 mm. All 48 active drops earned a hit, all medians were one, none reached three, four or eight. No counted hit occurred after permission expired. All 24 held controls remained inactive. The sole score difference was 154019 under locked exposure. At contact three, nearest delivered 65.9 mm/s upward and 48.5 mm rise, pooled 34.6 and 39.3, frozen 114.9 and 48.1. Raising the threshold to 50 mm erased the difference. At 35 and 40 mm frozen scored more than nearest on both clocks.

Compare all five joints across 7.07 s of common activity under uniform exposure and 7.13 s locked. Nearest produced more rapid measured reversals than frozen under uniform exposure and fewer under locked exposure. There was no consistent smoothness gain. Nearest's worst travel in the four intervals after the active window was 1.215° uniform and 1.726° locked, versus .836° and 1.799° pooled, 1.931° and 1.528° frozen. No active braking violations. No hardware evidence or safety change.

## Verification

Independent replay from recorded public observations checked the donor estimates, 1,301 active pitch decisions, 10,464 mechanical receipts, exposure schedules and permission windows. It did not regenerate the images or collisions. The raw `local_body` field is the startup table input. The first trace record's `lookup.body` is the estimate used on every subsequent active choice. The summary reports the latter.

From a clean output directory retaining the protocol, run the following from the repository root.

```sh
for g in 0 1 2 3
do
  .venv/bin/python -m scripts.continual.recall_at_rest "$g"
done
.venv/bin/python -m scripts.continual.recall_at_rest_score
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_recall_at_rest.py
```

Generation took 468.13 CPU seconds including children and verification 35.65. About 110 additional CPU seconds were spent in an interrupted generation under a colliding module name. The CL902 files were restored byte for byte before restarting. All published histories came from the restart.
