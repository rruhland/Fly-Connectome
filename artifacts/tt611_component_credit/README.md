# Does joint and timing credit improve the learned movement?

**Stop.** The arm learned to keep the first three TT553 axes and blend the two wrist axes over the whole stroke. This repaired one of seven exactly matched prior faults and retained all 24 prior successes *on training data*. The minimum three net repairs were not reached. The 16 disjoint transfer assignments remain unused. Choosing with only earlier rewards gave 23/31, versus 22/31 with shuffled credit and 24/31 for both the fixed mix and unchanged TT553.

The 32 assigned arrivals came from [TT609](../tt609_segment_transfer/README.md). A component either retains the current TT553 rate or averages it with the learned [TT607](../tt607_joint_segments/README.md) rate. The four components are the first three joints and the two wrist joints in the first ten and the next ten controls. Eight balanced combinations expose each component half of the time. The movement depends on the current public input every five ticks, with TT553 feedback at every tick. Every combination starts from the same physical approach on each training arrival. Reuse the two existing endpoint trials and run six new actions with the [short live grader](../tt610_fast_practice/README.md). The first three assigned cases also recheck the two endpoints.

| Components blended | Newly legal | Paid lost | Net |
|---|---:|---:|---:|
| None | 0 | 0 | 0 |
| Late only | 2 | 2 | 0 |
| Wrist throughout | 1 | 0 | +1 |
| Early wrist, late proximal | 2 | 2 | 0 |
| Early proximal, late wrist | 1 | 3 | −2 |
| Proximal throughout | 0 | 4 | −4 |
| Early only | 3 | 7 | −4 |
| All | 3 | 3 | 0 |

The cumulative choice uses net gain against TT553 with fewer lost returns preferred on ties. Marginal contrasts break remaining ties. The shuffled control permutes the non-stock reward assignments within each arrival using the same data. Before each update we grade the previous choice against its real outcome. This is matched practice with multiple interventions per observation. It does not qualify as single-stream play. The retained records took 257.7 CPU s excluding initialization, diagnosis and the interrupted partial set.

## One numerically mismatched bounce

On 6448 the proximal-only action produced an identical far strike, time and bounce location. The recorded ball position, velocity and spin differed at most 3.7e−15 m, 1.8e−12 m/s and 7.0e−12 rad/s at the bounce. The exact incoming fingerprint check stopped the worker. We repeated all eight assignments on that family, retained [the mismatch](unmatched-20.json.gz) and omitted that entire set from fitting. A sensitivity [test](../../tests/test_tt611_component_credit.py) assigns either possible label to that single action. Both yield the same trained choice, maximum net gain, pre-update score and stop decision.

[Protocol](protocol.json) · [Chronological rewards and checkpoints](fit.json) · [Controller](../../scripts/experimental/tt611_component_credit.py) · [Exact subset and recovery](../../scripts/experimental/tt611_exact_subset.py)

To fit from stored observations run `python -m scripts.experimental.tt611_exact_subset`. For a new run, issue the design command, then run parts 0, 1 and 2 in parallel. Part 2 halts at the exact check described above. Run the subset command once all three workers have ended. It reruns the flagged case, collects the remaining part 2 cases and fits the controller with the exact matches.
