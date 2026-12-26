"""CL1623. Score transfers of the within-opening visual and movement contrasts."""
from itertools import groupby
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np

from . import table_context as experiment
from .table_context import ROOT, forks, scoring

PRACTICE = forks.ROOT/'trials.json.gz'
ROLES = ('blind', 'visual', 'rotated')


def delayed(frames, receipt):
    """Only the latest permitted mask and one at least four ticks older."""
    usable = [f for f in frames if receipt-14 <= f['t'] <= receipt-2 and f['centers'] is not None]
    if not usable:
        return None
    last = usable[-1]
    prior = next((f for f in reversed(usable) if f['t']<=last['t']-4), None)
    if prior is None:
        return None
    now = np.asarray(last['centers']).ravel()
    return np.r_[now, now-np.asarray(prior['centers']).ravel()]


def sample(row):
    start = row['requests'][1]['tick']
    receipt = scoring.stamps(row)['receipt']
    x = delayed(row['frames'], receipt)
    onset = np.asarray(row['actions'][start:start+4])[:, :5]
    assert onset.shape == (4,5)
    return x, np.r_[onset.sum(axis=0), row['requests'][1]['choice']['f'][:2]]


def fit(groups):
    xs, ys, wrong = [], [], []
    support = []
    for group in groups:
        available = [(x,y) for x,y in group if x is not None]
        support.append(len(available))
        if len(available)<2:
            continue
        x, y = map(np.stack, zip(*available))
        xs.append(x-x.mean(axis=0))
        ys.append(y-y.mean(axis=0))
        wrong.append(np.roll(ys[-1], 1, axis=0))
    raw = np.vstack(xs)
    scale = np.maximum(np.sqrt((raw**2).mean(axis=0)), 1.)
    z = raw/scale
    solve = np.linalg.solve(z.T@z+4*np.eye(z.shape[1]), z.T)
    return dict(scale=scale.tolist(), support=support,
                visual=(solve@np.vstack(ys)).tolist(), rotated=(solve@np.vstack(wrong)).tolist())


def contrast(model, first, second):
    a, y0 = first
    b, y1 = second
    available = a is not None and b is not None
    truth = y1-y0
    predictions = {k:np.zeros_like(truth) for k in ROLES}
    if available:
        dx = (b-a)/model['scale']
        for role in ('visual', 'rotated'):
            predictions[role] = dx@model[role]
    def errors(s):
        return {k:float(np.linalg.norm(p[s]-truth[s])) for k,p in predictions.items()}
    return dict(available=available, truth=truth.tolist(), action_error=errors(slice(0,5)),
                cue_error=errors(slice(5,7)), predictions={k:p.tolist() for k,p in predictions.items()})


def score_model(comparisons):
    result = dict(n=len(comparisons), available=sum(c['available'] for c in comparisons))
    if not comparisons:
        return result
    for k in ('action_error', 'cue_error'):
        result[k] = {r:float(np.mean([c[k][r] for c in comparisons])) for r in ROLES}
    for role in ('blind', 'rotated'):
        gain = [c['action_error'][role]-c['action_error']['visual'] for c in comparisons]
        result[role+'_wins'] = sum(g>0 for g in gain)
        result[role+'_without_best'] = (sum(gain)-max(gain))/max(len(gain)-1,1)
    result['advance'] = result['available']>=4 and all(
        result['action_error']['visual']<=.9*result['action_error'][r] and
        result[r+'_without_best']>0 for r in ('blind', 'rotated'))
    return result


def motion(u, q):
    """Per-joint variation and turns over matched ticks, starting one tick before cue."""
    du = np.diff(u, axis=0)
    dq = np.diff(q, axis=0)
    def turns(x, threshold):
        return ((x[1:]*x[:-1]<0)&(abs(x[1:])>threshold)&(abs(x[:-1])>threshold)).sum(axis=0)
    speed = 60*dq
    jerk = 3600*np.diff(speed, n=2, axis=0)
    return dict(command_variation=abs(du).sum(0).tolist(), command_turns=turns(u,.001).tolist(),
                velocity_variation=abs(np.diff(speed, axis=0)).sum(0).tolist(),
                encoder_turns=turns(dq,.001).tolist(), peak_speed=abs(speed).max(0).tolist(),
                speed_rms=float(np.sqrt((speed**2).mean())),
                jerk_per_speed=float(np.sqrt((jerk**2).mean()/max(1.e-20,(speed**2).mean()))))


def outcome(row, donor):
    original = scoring.detail(row)
    if 'cross' not in row:
        return dict(original=original)
    cross = row['cross']
    i = row['requests'][1]['tick']
    j = donor['requests'][1]['tick']
    old = np.array(row['actions'])
    new = np.array(cross['actions'])
    expected = experiment.substitute(old[i:], donor['actions'][j:j+4])
    np.testing.assert_array_equal(old[:i], new[:i])
    np.testing.assert_array_equal(expected, new[i:])
    original_q = np.array([o[2] for o in row['obs']])
    crossed_q = np.array(cross['q'])
    np.testing.assert_array_equal(original_q[:i+1], crossed_q[:i+1])
    # Reuse the CL1617 native award parser. Timing, forecast and opponent fields
    # refer to the original branch, so retain only outcomes for this reissue.
    check = scoring.detail(dict(row, events=cross['events'], verified=cross['verified']))
    assert check['delivered'] and check['bounce']==original['bounce']
    n = min(20, len(old)-i, len(crossed_q)-i)
    assert n>=8
    window = slice(i-1, i+n)
    net_error = np.abs((new-old)[i:i+8,:5].sum(axis=0))
    return dict(original=original, changed=not np.array_equal(old,new), steps=n,
                new_legal=check['legal'], new_hit=check['hit'], zero_fill=cross['zero_fill'],
                residual=net_error.tolist(), peak_onset_shift=float(abs(new-old).max()),
                encoder_gap_8=float(np.linalg.norm(crossed_q[i+8]-original_q[i+8])),
                prior_motion=motion(old[window,:5],original_q[window]),
                cross_motion=motion(new[window,:5],crossed_q[window]))


def summarize(trials, practice):
    practice_ids = {r['card']['id'] for r in practice}
    assert len(practice_ids)==5 and len(practice)==20
    assert practice_ids.isdisjoint(r['card']['id'] for r in trials)
    batches = [[sample(r) for r in group] for _,group in groupby(practice,key=lambda r:r['i'])]
    model = fit(batches)
    groups = []
    details = []
    comparisons = []
    for key, rows in groupby(trials, key=lambda r:(r['panel'],r['i'])):
        pair = list(rows)
        assert key == experiment.ASSIGN[len(groups)]
        diagnostic = scoring.group(pair)
        prior = diagnostic['cases'][0]
        assert prior['delivered'] and not prior['hit']
        cases = [outcome(a,b) for a,b in zip(pair, reversed(pair))]
        details.extend(cases)
        group = dict(panel=key[0], index=key[1], diagnostic=diagnostic, cases=cases)
        if len(pair)==2 and all(map(experiment.eligible,pair)):
            comp = contrast(model, *map(sample,pair))
            comparisons.append(comp)
            group['contrast'] = comp
        groups.append(group)
    cross = [d for d in details if 'new_legal' in d]
    transitions = dict(n=len(cross), changed=sum(d['changed'] for d in cross),
        prior_legal=sum(d['original']['legal'] for d in cross), new_legal=sum(d['new_legal'] for d in cross),
        prior_hit=sum(d['original']['hit'] for d in cross), new_hit=sum(d['new_hit'] for d in cross),
        saves=sum(d['new_legal'] and not d['original']['legal'] for d in cross),
        lost=sum(not d['new_legal'] and d['original']['legal'] for d in cross),
        clipped=sum(max(d['residual'])>1.e-10 for d in cross))
    if cross:
        for k in ('prior_motion','cross_motion'):
            transitions[k] = {field:np.mean([d[k][field] for d in cross],axis=0).tolist()
                              for field in cross[0][k]}
    return dict(groups=groups, timing=scoring.summary(trials)['timing'], model=model,
                counts=scoring.summary(trials)['counts'], opportunity=sum(
                    g['diagnostic']['eligible'] for g in groups),
                visual=score_model(comparisons), transitions=transitions)


def load(path):
    with gzip.open(path, 'rt') as f:
        d = json.load(f)
    assert all(scoring.digest(k)==v for k,v in d['pins'].items())
    return d


def main():
    archive = ROOT/'trials.json.gz'
    d = load(archive)
    prior = load(PRACTICE)
    stats = summarize(d['rows'], prior['rows'])
    stats.update(native_cpu=d['cpu'], score_cpu=process_time(),
                 pins={str(p.resolve().relative_to(Path.cwd())):scoring.digest(p)
                       for p in (archive, PRACTICE, Path(__file__))})
    (ROOT/'results.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    print(stats['counts'],stats['opportunity'], stats['visual'], stats['transitions'])


if __name__ == '__main__':
    main()
