# CL275 · Transferring a low stroke between launches

[Protocol](PROTOCOL.md) · [Direct motor](../../scripts/continual/shared_stroke.py) · [Branches](../../scripts/continual/shared_trials.py) · [Trials](trials.json) · [Score](results.json)

At the previous legal receipt, start the same motion from CL274 for up to 15 controls. When the first incoming estimate is low and moving right, use a fixed practice stroke from the opposite panel. Wind up at the usual decision. Time the strike from the ordinary optical onset packet. Otherwise let the stock controller choose from the changed arm state. All nine activations across 114 legal receipts are included. Both sets informed the design.

| Rule | Stable rescues on CL242 | Displaced wins on CL242 | CL255 displaced wins | Net over 114 |
|---|---:|---:|---:|---:|
| Same stroke, no early movement | 0 | 0 | 0 | 0 |
| Early movement | 4 | 1 | 2 | +1 |
| Also require negative outgoing lateral velocity | 4 | 0 | 0 | +4 |

The four rescues include three shots timed from the stroke on 12658, plus one from the stroke on 15328. Each survived both ±1 mm checks. The wider rule lost three wins **despite reverting to the original stroke selector**. The motion before that decision had already changed the arm. The additional condition excluded those three inputs. It was selected retrospectively and needs independent testing. No online adaptation here.

Original commands matched exactly using recorded public references. All nine stock outcome labels matched. The intervening arm motion used real command intervals and the CL274 isolated arm check. These trials hold the original camera and opponent response fixed. The next test must include live perception, interaction and later shots.

Under CL161 settings run `python -m scripts.continual.shared_trials`, then `python -m scripts.continual.shared_stroke_score`. The stored extra states skip CL255 replay. Completed trials including capture took 28.70 CPU seconds. Excludes a setup and capture attempt that failed before scoring because simulated and recorded joint reference reconstruction differed by 1.49e−13 in the command comparison.
