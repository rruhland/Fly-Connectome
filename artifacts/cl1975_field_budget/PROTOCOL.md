# CL1975 · How much does the unequal joint response matter?

The CL1956 simulation uses symmetric steps of at most eight encoder counts
per 33 ms and four counts of change. In the eight previously reviewed
Reactive 8 traces the largest opening-direction elbow increment per trace
was 10–17 counts in magnitude, while positive elbow increments during
recovery were at most eight. This might help estimate capacity for a
repeated strike without changing travel. It also suggests a risk that the
policy depends on a motion direction the older arm never demonstrated.
These are observed traces, not a new allowance for operation.

Offline simulation only. Keep every joint within 34 counts of Ready and
the same camera, motors and physics. Compare symmetric CL1956 training
with three bounded alternatives. Split the positive and negative pitch
rate ceilings, use a more restrictive return direction, and vary how fast
the rate can change. Include one variant that stays entirely within the
34/8/4 simulation limits. Start each policy from the same older Desk
weights and give identical fresh Desk draws and training steps. No new
pre-positioning, clocked reference action, targets, action teacher or
backpropagation. Do not set speed, limit, power or any other hardware
property. These are exploratory **rate budgets in simulation**, subject
to unvalidated extrapolation, load and stopping behavior.

Score all new stationary starts including all failures, opening sign,
power through second, third, fourth and eighth, stricter rise at 50 mm,
motion, normalized jerk and after-motion at a frozen reference. Compare
exposure to both signs beyond ranges seen on the physical arm. Use the
CL1956 fast delayed sensor. For a gain on Desk pairs with no opening loss
and no increase in measured normalized jerk, verify direct motion over
full paired observations on a separate responsive Desk sample. Prefer
motors with no loss of settling behavior and no more reversals. Any later
test of continual adaptation needs separate comparisons to fixed motors.
