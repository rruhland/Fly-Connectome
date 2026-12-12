# One teacher intervention on each short game

[Protocol](protocol.json) · [All fourteen](repairs.json) · [Source](../../scripts/experimental/tt883_one_repair.py)

After locking [TT872](../tt872_fresh_competence/README.md), take all 14 games that failed below 30. Replay every earlier command up to the cue of the eventual arm failure. Match the delivered shot, optics and body. Give the TT476 planning teacher its usual public inputs and reissue its commands through the award.

**The teacher repaired 11 of 14**, including both immediate misses. Dispatch used hindsight. No player could claim these scores. This cost 279 worker CPU seconds. Check [survival after handoff](../tt884_handoff_survival/README.md) before estimating how much one such save might help.

Run `python -m scripts.experimental.tt883_one_repair 0` plus workers 2 and 3, then `report`.
