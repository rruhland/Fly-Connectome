# CL519 · Can the exposure clock work with recorded camera timestamps?

Build a disconnected replay using CL495 sensing and expiry, with the CL516 flight fit dated at the outside exposure on each individual measurement. Preserve fractional capture ticks. Do not assume an actual camera period or constant delivery latency. No output to devices.

Compare quantized control proposals to each CL516 tape after rounding the initial reference. Require unchanged commands through optical expiry on regular packets. Also use the two CL466 synthetic recordings through CL495 at three processing budgets and simulated jitter, a longer transport delay, and the original 50 synthetic outages. Require identical nominal proposals across the three fixed budgets, no movement on startup failure, and expiry within six ticks of each cut. Measured processing replay is descriptive. Motion on already recorded pixels says nothing about closed-loop scores. Keep raw pixels and registration local.
