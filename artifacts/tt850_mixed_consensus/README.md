# Historical transfer outside the four development rosters

[Protocol](protocol.json) · [Implementation](../../scripts/experimental/tt850_mixed_consensus.py). First 12 mixed starts of TT614 and TT708. No overlap by launch fingerprint with TT830. Assignments previously used in older research. Each deck and arm starts from the same TT811 online endpoint. Carry through each block independently. All games live.

Run `python -m scripts.experimental.tt850_mixed_consensus 0` through worker 3, then `report`. Worker 0 is TT614 trio, 1 TT614 prior, 2 TT708 trio, 3 TT708 prior. Keep every streak through arm failure. Run `python -m scripts.experimental.tt851_transfer_audit mixed` after the two blocks.
