# Specialized low movement across mixed courses

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt975_low_mixed.py)

Take every actual forward-low delivery on four other historical courses. At the first earlier outgoing camera packet, choose the TT971 posture and use the unchanged TT974 optical trigger and left movement. The player gets no delivery label. The choice to test this skill in isolation uses hindsight.

The trigger recognized all 17 left cases and stayed silent on the other 19 deliveries. The prepared skill returned 8 of 17, as did the original controller. Four failures were saved and four wins lost. This is evidence that a single movement transferred in some cases. It missed the advancement threshold. Do not tune the trigger. The nine remaining left failures and all other shots need a more general solution.

Replaying the complete native trajectories twice cost 577 CPU seconds. Run the module for slots 0 to 2 with `run` then `report`. All first arrivals matched and the second command reissue had identical event digests.
