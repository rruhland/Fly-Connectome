# CL001 · Predicting the effect of a changed command

Historical screen on the December 13 archive. Written after inspecting schemas, timing alignment, available windows and launch IDs, before fitting. The motor, calibration and action choices stay fixed. No new games or qualification.

## Question

Can a joint response learned during ordinary play improve estimates of how *changing* a movement affects the body on another launch? Can this same estimator anticipate the first movements of a wrist-only bounce under altered dynamics? Predicting inertia alone cannot resolve an action difference.

## Model and information

For each of the five driven joints, predict the next angular increment from the previous increment and the newly commanded reference minus current encoder position. Use regularized sequential least squares, starting from coefficients (0, 0.5) with diagonal precision 0.05² in radian units. Maintain inverse precision for an uncertainty diagnostic. No intercept, scaling fit, hyperparameter search, camera features, labels, teacher grade, native contact state or physics inputs. Test this narrow body component before adding vision. A public legal/fault label filters updates only for the two source ablations. Future encoder readings are labels only. Work in 60 Hz ticks and score absolute errors in milliradians.

## Data and order

- Fit the shared prior once, in file and stroke order, on TT2260 online fixed-00 through fixed-11. For each recorded stroke use adjacent in-window readings from index 1 through the penultimate tick. Check each applied target against the recorded normalized command, public joint limits and current reference. Keep all ordinary wins and losses. Omit unrecorded gaps.
- Use TT2321 groups 14–33 (rapid) and 34–76 (deep) as separate streams. Join TT2320 prefixes to TT2303 and TT2103 for launch grouping. Assert disjoint launch IDs. Keep the first arrival per launch, in archive order. Never count repeated teacher attempts as experience. For evaluation only, take the first six predefined options at the identical prefix. Score the five differences vs option zero in encoder position after three ticks from their first three applied targets. Initial velocity and posture differences are zero. Propagate the linear difference equation offline. After scoring, learn from **only** option zero, steps 1 through 12 inclusive, using the applied reference at each index. Do not learn from siblings or adaptive attempts. No teacher rollout in a controller.
- For wrist transfer use one recorded trajectory per altered release, TT2344 AI–AL assumed and TT2380 AM–AP table. Restore the same table prior independently for each release. Predict the next encoder change before each update starting at tick 1, using the actual issued command. Measure the first, first five and first 60 active transitions (any applied target increment over 0.001 radians). Update on active transitions only. Keep missing counts explicit. These are tests on fixed action histories from a supplied bouncing controller, with multiple changes at once.

## Controls and decision

Table comparisons include prior plus ongoing updates, frozen prior, cold updating, reset to prior per launch (equal to frozen before scoring), constant half-error servo, zero action effect, a cyclic reassignment of the five alternative predictions, and source priors fitted only on wins or only on faults followed by ordinary updates. Wrist controls include cold, frozen, constant servo, unchanged position, unchanged velocity and both restricted priors. Cold equals resetting to an untrained model at each new task stream. The wrist assay resets to the table model before every drop.

Average over joints and actions within a launch first. Report first group and first five launch groups separately from all. For each table stream require >=10% lower first-five paired effect MAE than both frozen and cold, positive advantage vs each after excluding the single best gain, and lower full error than shuffled and simple controls. Require the same 10% vs frozen and cold for mean first-five active error across wrist releases, with the same exclusion check. Report each test separately. A good frozen prior alone warrants testing what changes with the body. If online advantage fails, do not promote this estimator to the controller or tune neighboring gains. Isolate distribution shift, observability or control authority next. No behavioral or hardware claims.
