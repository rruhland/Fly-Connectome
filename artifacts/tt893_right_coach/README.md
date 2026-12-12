# Acquire a right-side movement from right-side experience

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt893_right_coach.py)

[TT874](../tt874_right_transfer/README.md) mirrored the whole movement. [TT890](../tt890_contact_frame/README.md) transferred relative contact effects. Neither gave a useful right-side response. To isolate the value of the movement from prior knowledge about when to use it, collect right-side examples before transferring that knowledge.

Take all eight right-cue misses of the TT874 base motor. Match each in order to the nearest unused paid shot from the same right practice course, using the projected camera estimate at onset. Recreate all 16 approaches under native physics, give the public camera and body observations to the training coach, and reissue its actions independently. The teacher returned **14 of 16**, rescuing seven missed shots and preserving seven wins. The matched sample used hindsight. It is for skill acquisition only.

Run `python -m scripts.experimental.tt893_right_coach run`. Saved CPU cost 128 seconds.
