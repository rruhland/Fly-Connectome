# Correct a one-read offset in the new stream

After the first transfer run and before the rerun, preserve every dependency of lock.json (sha256 25e20691836e91a619fb09ce93ede72cc12de2950b68d6116804a9a72b88b7da), audit-stride.json.gz (bb3850297097a30a343f2b7f292c7691994f480cf83c5f2a36a277384c69d1c1), reissue.json (24e1e909ddf92883229b481352564d6c4eb2d99c241d0044fe240bc5f2625196).

The pinned mode and stored motor in RISE and TRANSFER specify +4. The pinned new Stream incremented its next packet counter before calling start, passing +5 to change with the +4 observation. Its integrated wrapper reproduced that implementation on CL2063 carry, with 45 versus 43 landed. The subsequent independent comparison to the original early_cold development movement failed on the first earlier game at command +4. Retain those files as the unintended +5 test.

Correct only the command index supplied to start. Keep the same observations, forecasts, learning, motor, transition, roles and evaluation gates. Save corrected results separately, prefixed exact-. Require exact graded replay on all three original panels for fixed, early_cold and early_raw before trusting the adapter, then check the integrated player. CL2063 carry is now an inspected archive. Evaluate the prespecified +4 variant for engineering transfer, with neither attempt treated as fresh qualification.
