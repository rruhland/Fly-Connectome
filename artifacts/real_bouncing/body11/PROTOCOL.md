# Body 11 · Forecast an observable effect of a stroke

A good fit to earlier motor commands has repeatedly failed to transfer to
more rises. Test a different criterion. At a descending approach, forecast
the next rise above the paddle from optical motion, joint feedback and
acknowledged targets. Reuse the CL694 table prior, PAN controller and
staggered 20 Hz views. This predictor is initially an observer. It has
no access to simulator state, including elapsed time since a true hit.
Use only labels from the Vision 09 optical estimator, available after a
drop. Independently score against the evaluator after predictions are fixed.
Apex estimation and forecast accuracy are different tasks.

Develop on 473–476. Train the starting predictor on these public records.
Hold new nominal 15901–15906, loaded 16001–16006 and mixed 16101–16106.
Use the Vision 12 turns and alternating ±1 tick camera skew. Run two
controllers, restarting PAN's joint regression from the table or
carrying its full prior motor fit. A predictor updates only after
forecasting one entire drop. Start each sequence at the same development
fit. No examples cross held panels or controllers. Compare frozen,
online, cold, approach-only, omitted commands, deliberately mismatched
commands, and constant 16 cm. Compare to the estimated incoming rise.
Report coverage, leads, errors on qualified rises, early and later drops,
wins and losses by whole drop, and errors on previously accurate cases.
Treat misses separately. They do not supply zero-height training labels.

Do not promote a feedback change unless including actions reduces error
against omitted and displaced actions and updating improves on the frozen
predictor, including after removing the largest gain. Assess adverse
conditions separately. The actuating controller comparison is in Controls
16–18. No claim of closed-loop improvement on observational data.
