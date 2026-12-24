# CL853 · Exact exposure reuse in matched offline trials

Implement an opt-in process-local context confined to one room and seed. Reuse only exact camera images. Require all sampled frame values, lens and sensor inputs, image index, background and noise to agree before a hit. Run each tracker, controller and simulator independently. Bound cache payload and discard it on exit. No changes to existing studies.

Benchmark one CL845 release including carry and frozen and the CL851 response controls on that same release. Include an identical repeat. Run fresh and shared in one process with one OpenCV thread, equal clocks and horizons. Compare the entire serialized trial including observation history, detections, commands, actual movements and outcomes. Require byte equality and lower total Python CPU time to recommend further use. Include a direct image comparison and deliberate late subframe change. Stop if there is no benefit. No policy or behavior claim.
