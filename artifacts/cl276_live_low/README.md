# CL276 · A preemptive low stroke in live games

[Protocol](PROTOCOL.md) · [Camera player](../../scripts/continual/live_low.py) · [Native reissue](../../scripts/continual/live_low_replay.py) · [Audit](../../scripts/continual/live_low_score.py) · [Results](results.json)

In sixteen complete development starts the [CL275](../cl275_shared_stroke/README.md) movement increased legal returns from **39 to 47**. Four games grew and twelve kept the original count. Removing the largest gain left five additional legal returns. The median stayed at two and there were still three immediate failures. The opening is unchanged. The four groups were selected to contain every known activation in CL242. These results measure execution on development starts with fixed memory. They cannot establish a fresh performance estimate or online learning.

| Launch at first action change | Original | Live | Early setup followed by |
|---|---:|---:|---|
| 15328 | 11 | 12 | Low stroke, saved |
| 9445 | 2 | 2 | Stock stroke, lost as before |
| 13069 | 5 | 7 | Low stroke, saved |
| 3832 | 2 | 5 | Low stroke, saved |
| 13050 | 5 | 5 | Stock stroke, kept win |
| 12658 | 2 | 4 | Low stroke, saved |

The low stroke itself was issued five times. All four transfers from the earlier study survived live perception and received another legal reply. A new opportunity on launch 3832 failed the second time the arm used the stroke. That game began with unplayable feed 8766 which contributed zero. The next serve started at zero.

The controller used public stereo ball estimates and body observations. On a legal receipt after an earned shot it decided whether to start moving while the ball was still outbound. At the normal incoming decision it could use the practiced low pose or the original controller. The first optical packet of the ordinary swing window supplied the strike timing. The deployed motor selected no targets by search. Each panel used a demonstration from the other panel. The trigger was designed using previously seen games.

Native reissue verified all sixteen games through actual arm failure, including contact and placement agreement. Public reconstruction checked preparation and stroke commands. Each first action divergence occurred one tick after credit. The reactive opponent returned 47/47 with first choices. There were 39 multi-property changes and 22 consecutive changes, with 26 and 15 legal arm answers respectively. Spin changed on 23 replies and angle on only eight. This sample cannot establish 99% reliability.

Under CL161 settings use the tracked stroke export or `python -m scripts.continual.live_low export`. In an empty output tree run `python -m scripts.continual.live_low`, `python -m scripts.continual.live_low_replay` and `python -m scripts.continual.live_low_score`. Generation, reissue and scoring recorded 275.12 CPU seconds.
