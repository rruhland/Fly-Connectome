# Matched stationary comparator

At CL569 launch, inspection of CL560 revealed an implementation detail that matters for matched physics. The old hold command is exactly zero but all moving arms initially align the continuous simulated reference to the quantized encoder, up to half a count per joint. Keep CL560 hold for context. Add a matched stationary arm with exactly that same alignment and no subsequent movements. Require exact action and first-contact agreement against this arm, recording any mismatch against the old hold as well. No change to delayed treatments or thresholds.
