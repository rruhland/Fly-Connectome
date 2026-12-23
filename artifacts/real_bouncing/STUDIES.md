# Physical transfer study index

[Research handoff](../../docs/reconstruction/REAL_BOUNCING_TRANSFER.md) · [Decisions](README.md) · [Latest arm results](desk65/README.md)

Each link opens the study record with its methods, evidence and limitations. Numbers are chronological within each series. Many desk and control studies are simulations or counterfactual replays. Use the method in each report to identify the evidence. Launcher names in historical reports may now open a newer build.

## Body

- [Body 01 · Table memory helps early forecasts but misses command effects](body01/README.md)
- [Body 02 · Which commands train the inverse?](body02/README.md)
- [Body 03 · Longer-horizon interventions](body03/README.md)
- [Body 04 · Forecasts on the real SO-101 encoder trace](body04/README.md)
- [Body 05 · Use motion history when the target changes](body05/README.md)
- [Body 06 · Multiple poses reveal large changes in paddle roll](body06/README.md)
- [Body 07 · Reversals in a 2.4 second joint experiment](body07/README.md)
- [Body 08 · Learning through isolated feedback errors](body08/README.md)
- [Body 09 · Retarget replay with a perturbed encoder](body09/README.md)
- [Body 10 · Filtered PAN with varied encoder glitches](body10/README.md)
- [Body 11 · Predicting the next rise before impact](body11/README.md)
- [Body 12 · Learning to estimate rise height from earlier drops](body12/README.md)
- [Body 13 · Learning where the ball comes back](body13/README.md)

## Vision

- [Vision 01 · A local flight estimate from positions alone](vision01/README.md)
- [Vision 02 · One reversal ahead](vision02/README.md)
- [Vision 03 · Explore with the arm to register stereo](vision03/README.md)
- [Vision 04 · Fixed and moving view](vision04/README.md)
- [Vision 05 · The clock matters](vision05/README.md)
- [Vision 06 · Learn which optical clock predicts better](vision06/README.md)
- [Vision 07 · Auto detection on wrist and tabletop frames](vision07/README.md)
- [Vision 08 · Recovery in changing illumination](vision08/README.md)
- [Vision 09 · Measuring a rise from the moving face](vision09/README.md)
- [Vision 10 · Resolving an impact seen at two different times](vision10/README.md)
- [Vision 11 · Low-light recovery](vision11/README.md)
- [Vision 12 · Reorienting a camera during play](vision12/README.md)
- [Vision 13 · Following a gradual turn of the table camera](vision13/README.md)
- [Vision 14 · When the camera turns and shifts](vision14/README.md)

## Control

- [Control 01 · Repeated bouncing with a goal after table tennis](control01/README.md)
- [Control 02 · Sensing delay and rate](control02/README.md)
- [Control 03 · Exposure timestamps](control03/README.md)
- [Control 04 · Estimating delay did not fix strike timing](control04/README.md)
- [Control 05 · Auto camera learning survives a changed view](control05/README.md)
- [Control 06 · The inferred grip changes motor performance](control06/README.md)
- [Control 07 · Simulated follower profile](control07/README.md)
- [Control 08 · Response to short reversals](control08/README.md)
- [Control 09 · Operating near the Sandbox ceiling](control09/README.md)
- [Control 10 · Selective inverse updates](control10/README.md)
- [Control 11 · One-release rehearsal](control11/README.md)
- [Control 12 · Earlier optical onset lost successful drops](control12/README.md)
- [Control 13 · Separating the extra corrections](control13/README.md)
- [Control 14 · Corrected stereo in the practice runner](control14/README.md)
- [Control 15 · Better command estimates did not improve bouncing](control15/README.md)
- [Control 16 · Persistent practice](control16/README.md)
- [Control 17 · Retaining evidence separately from the inverse](control17/README.md)
- [Control 18 · Confidence transfer did not replicate](control18/README.md)
- [Control 19 · Measured and internal command histories](control19/README.md)
- [Control 20 · Does rechecking saved motor learning improve bouncing?](control20/README.md)
- [Control 21 · Learned response to verified steering changes](control21/README.md)
- [Control 22 · Continuous correction from measured steering effects](control22/README.md)
- [Control 23 · Does saved learning point toward the requested movement?](control23/README.md)

## Desk

### Acquisition and first movement

- [Desk 01 · First-contact timing without a camera survey](desk01/README.md)
- [Desk 02 · Short exposures under changing illumination](desk02/README.md)
- [Desk 03 · Will the ball come back onto the blade?](desk03/README.md)
- [Desk 04 · Learning the strength of the next stroke](desk04/README.md)
- [Desk 05 · When the table camera moves](desk05/README.md)
- [Desk 06 · Repeating a lift without carrying too much pitch](desk06/README.md)
- [Desk 07 · Recovering the drop pose under load](desk07/README.md)
- [Desk 08 · Lift travel and the loaded pose](desk08/README.md)
- [Desk 09 · Time between a camera read and a usable mark](desk09/README.md)
- [Desk 10 · Where the first joint increment starts](desk10/README.md)
- [Desk 11 · Does the online fit actually change movement?](desk11/README.md)
- [Desk 12 · How much of the lift is still pending?](desk12/README.md)
- [Desk 13 · Can we see release early enough to lift?](desk13/README.md)
- [Desk 14 · How much does the shutter cost?](desk14/README.md)

### Release timing and moving cameras

- [Desk 15 · How much falling time is available?](desk15/README.md)
- [Desk 16 · Can the first rise predict an edge miss?](desk16/README.md)
- [Desk 17 · Preserve the table lift while adapting to joint feedback](desk17/README.md)
- [Desk 18 · Where does the first stroke lose time?](desk18/README.md)
- [Desk 19 · Schedule the feedback read around the table camera](desk19/README.md)
- [Desk 20 · Keep the ball in view across short gaps](desk20/README.md)
- [Desk 21 · Which part of the motor memory helps?](desk21/README.md)
- [Desk 22 · When can the paddle respond?](desk22/README.md)
- [Desk 23 · Keep the held ball in both cameras](desk23/README.md)
- [Desk 24 · What happens when lift targets outrun the joints?](desk24/README.md)
- [Desk 25 · Keep the table view aligned during a turn](desk25/README.md)
- [Desk 26 · Recognize a different ball during the drop hold](desk26/README.md)
- [Desk 27 · How late is the paddle image?](desk27/README.md)
- [Desk 28 · Why did the arm stay still?](desk28/README.md)

### Lift, recovery and repeated contacts

- [Desk 29 · How much lift arrived in time?](desk29/README.md)
- [Desk 30 · Keeping a drop visible to both cameras](desk30/README.md)
- [Desk 31 · When does motor learning change a lift?](desk31/README.md)
- [Desk 32 · Recover the visible paddle rim](desk32/README.md)
- [Desk 33 · Did the hand move with the ball?](desk33/README.md)
- [Desk 34 · Keep lift while correcting tilt](desk34/README.md)
- [Desk 35 · Recover some lift travel before the next hit](desk35/README.md)
- [Desk 36 · Wait for visible separation on ambiguous drops](desk36/README.md)
- [Desk 37 · Save lift travel for later hits](desk37/README.md)
- [Desk 38 · A second lift for slow wrists](desk38/README.md)
- [Desk 39 · Earlier release cues and sudden tracking jumps](desk39/README.md)
- [Desk 40 · Does the last drop help the next one?](desk40/README.md)
- [Desk 41 · Catch the rise before the next lift](desk41/README.md)
- [Desk 42 · Does the paddle have enough speed at the second hit?](desk42/README.md)

### Steering, grip changes and non-drops

- [Desk 43 · Keeping the next landing on the paddle](desk43/README.md)
- [Desk 44 · Can a drop reveal which way to turn the paddle?](desk44/README.md)
- [Desk 45 · Measuring how real joints rotate the visible paddle](desk45/README.md)
- [Desk 46 · Did the ball leave the hand?](desk46/README.md)
- [Desk 47 · Finding the correct paddle after a camera change](desk47/README.md)
- [Desk 48 · Can a visible rebound guide the next wrist angle?](desk48/README.md)
- [Desk 49 · Can the arm change pitch without losing the second lift?](desk49/README.md)
- [Desk 50 · Camera timing on a slow wrist](desk50/README.md)
- [Desk 51 · Predicting the next frame while holding the paddle](desk51/README.md)
- [Desk 52 · Where would a person following the ring drop the ball?](desk52/README.md)
- [Desk 53 · When the hand moves with the ball](desk53/README.md)
- [Desk 54 · When to relearn the arm's response](desk54/README.md)
- [Desk 55 · Getting the first lift through wrist slack](desk55/README.md)
- [Desk 56 · Paddle motion when the hand keeps the ball](desk56/README.md)
- [Desk 57 · Distinguishing a carried ball from a release](desk57/README.md)

### Hardware sessions and reactive control

- [Desk 58 · Physical wrist and lift checks](desk58/README.md)
- [Desk 59 · Measured feedback on the black-face grip](desk59/README.md)
- [Desk 60 · What delayed the first lift?](desk60/README.md)
- [Desk 61 · Smoother lifts on short rebounds](desk61/README.md)
- [Desk 62 · Two views of Reactive 6](desk62/README.md)
- [Desk 63 · Reactive 7](desk63/README.md)
- [Desk 64 · Reactive 8](desk64/README.md)
- [Desk 65 · What Reactive 8 did on the arm](desk65/README.md)
