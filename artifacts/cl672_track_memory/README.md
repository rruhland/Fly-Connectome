# CL672 · Continued updates helped more than keeping the old correction

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/track_memory.py) · [Audit](../../scripts/continual/track_memory_score.py) · [Tests](../../tests/test_track_memory.py) · [Results](results.json)

Twelve matched simulated first drops from [CL667](../cl667_motion_innovation/README.md) and [CL669](../cl669_context_flight/README.md). All arms begin each drop with the same table-trained joint and visual models. The arm map learns throughout. Only the vertical correction learned from successive stereo positions changes. A gap or visually detected reversal starts a new track. Three observations are required for a new acceleration estimate. The learner never receives the contact time. These are reused development conditions under ±22% gravity.

| Optical writes | Flights |
|---|---:|
| None | 60 |
| First track only, retain correction | 71 |
| After first track only | 74 |
| All, accumulating | 82 |
| All, clear correction on each new track | 88 |

The first eligible estimate of the next track arrived on cycle 20–26, after contact in all 36 interventions. Commands and observations matched the appropriate earlier comparison through the common prefix. Every intervention changed a command. First changed action indices span 26–38 for stopping, 22–32 for delayed learning, and 20–32 for clearing.

Continuing to update after the first track added 11 flights over first-only across nine gains and zero losses, +5 and +6 across gravity regimes, +9 removing the biggest gain. Delaying updates still added 14 over static optics, +10 and +4 with eight gains and one loss. The initial estimate independently helped against static too. These differences need not add because changed movements alter the next observations.

Keeping earlier corrections lost six to clearing, entirely in low gravity. Clearing need not be better under normal gravity. The useful effect demonstrated here is continued visual adaptation within a drop. There is no new claim about memory between starts, true contact segmentation, or a need for table training of the visual model.

Use the same local simulated wrist profile as CL603. Run `python -m scripts.continual.native_batch track_memory 0 1 2 3` followed by `python -m scripts.continual.track_memory_score`. Native dynamics and public reissue checked. Recorded CPU 466.39 s.
