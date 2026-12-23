"""Experimental alignment of acknowledged actions with delayed encoders."""
from collections import deque


def align(learner, delay, mode="aligned"):
    """Use an extra delay in bus samples when fitting the table horizons.

    At endpoint j the h-th history row comes from j-h-delay. Both scoring
    and fitting use the table horizon 2*h, treating the extra time as dead
    time. No encoder, command, continuity check or controller clock shifts.
    Install once on a new competition. Carry memory only within one rule.
    """
    if type(delay) is not int or not 0 <= delay <= learner.history.maxlen:
        raise ValueError("Expected a bounded delay in whole samples")
    if mode not in ("aligned", "recent", "labels"):
        raise ValueError("Unknown association")
    if learner.tick is not None or hasattr(learner, "alignment"):
        raise ValueError("Install once before the first observation")
    learner.alignment = delay, mode
    if not delay:
        return
    pending = deque(maxlen=delay)
    acknowledge, reset = learner.acknowledge, learner.reset

    def clear():
        reset()
        pending.clear()

    def accept(issued):
        # Keep the latest real 'last' and 'expected' even during warmup.
        # Appending to a full history has already evicted its oldest row.
        acknowledge(issued)
        latest = learner.history.pop(), learner.validity.pop()
        if len(pending) == delay:
            start, valid = pending.popleft()
            if mode == "recent":
                # Matched warmup and pair counts on clean feedback.
                start, valid = latest
            elif mode == "labels":
                # Wrong action at the same starting state and endpoint.
                start = start.copy()
                start[5] = latest[0][5]
                valid = valid & latest[1]
            learner.history.append(start)
            learner.validity.append(valid)
        pending.append(latest)

    learner.reset = clear
    learner.acknowledge = accept
