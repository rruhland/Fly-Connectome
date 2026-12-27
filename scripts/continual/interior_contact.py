"""CL1905. Two spatially separated impact families for offline diagnosis."""
import numpy as np

BANDS = {'front': (-1.43, -1.18), 'back': (-1.70, -1.44)}
GROUPS = ('early_front', 'early_back', 'cue_front', 'cue_back')


def targets(track):
    # CL939 seeds alternate in groups of sixteen.
    rows = []
    for lo, hi in BANDS.values():
        legal = track[(track[:, 2] >= lo) & (track[:, 2] <= hi) & (60.*track[:, 0] > 7.)]
        if not len(legal):
            raise ValueError('missing native flight interval')
        rows.append(legal[np.rint(np.linspace(0, len(legal)-1, 16)).astype(int)])
    return np.vstack(rows)


def separated(costs, times, count=3):
    chosen = []
    for ix in np.argsort(costs):
        if all(abs(times[j]-times[ix]) >= 1.-1.e-8 for j in chosen):
            chosen.append(int(ix))
        if len(chosen) == count:
            break
    return chosen


def proposals(teacher, arm, shift, target, ref, cap, limits, lead):
    target = target.copy()
    target[:, 0] += lead/60.
    codes, cost = teacher.solve(arm, shift, target, ref, cap, limits)
    # Advance the goal one impact increment to allow for lag.
    codes[:, :5] += codes[:, 5:10]
    for family, indices in zip(BANDS, np.array_split(np.arange(32), 2)):
        for k in separated(cost[indices], codes[indices, 10]):
            j = indices[k]
            yield dict(family=family, index=int(j), cost=float(cost[j]), code=codes[j].tolist(),
                       target=target[j].tolist(), lead=lead)


def interior(grade):
    return grade['win'] and grade['radius'] is not None and grade['radius'] <= .05


def stable(trial):
    return len(trial['grades']) >= 3 and all(interior(g) for g in trial['grades'])
