# CL1599 supplemental audit · What information arrived at the center?

This comparison follows the one vs seven detections already observed in the main development test. At the later decision the arm has measured the first displacement and selected another request. Neither piece of evidence was available at the earlier decision. Attribute the measurement difference on identical windows. Keep all primary results.

1. At read i, give the stored one-read-early distributions the newly measured incoming displacement. Keep the earlier second-leg samples, weights, and donors exactly fixed. No new request.
2. Select again using the read i encoders but treat the request at i as unchanged for the query only. Preserve the historical request features and completed labels of the direct comparator. As a control for the expected query mismatch also fit and apply the memory with all requests delayed one read. Both have the same measured incoming displacement.
3. Compare with the full read i reference and check its reproduction. The query-only change must be exactly immaterial for all joint targets unchanged at the center. Separate forecasts on changed and unchanged centers. Report paired calls gained and displaced, false calls, Brier loss and second-displacement error. No tuning or controller changes.
