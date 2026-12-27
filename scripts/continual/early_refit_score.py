"""CL1696. Paired changes in legality, measured motion and prequential prediction."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import early_refit_native as run, award_pan_score as motion
from .early_refit import ROLES, SOURCE, ROOT, pace, meeting
from .late_meeting_capture import cpu, digest, pins

TRIALS = ROOT/'trials.json.gz'
OUT = ROOT/'results.json'
MEASURES = ('hit', 'legal', 'stable')


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def checked(r):
    # Only nominal wins can be legal at all three heights.
    ids = [i for i in r['native'] if r['legal'][i]]
    assert r['checked']==ids
    assert len(r['checks'])==(2 if ids else 0)
    for j,i in enumerate(ids):
        assert r['stable'][i]==all(h[j] for h in r['checks'])
    assert not any(w and not h or s and not w for h,w,s in
                   zip(r['hit'], r['legal'], r['stable'], strict=True))


def predictions(files, trials):
    from . import first_states as states, intercept_memory_trials as direct
    bank, _, _ = direct.training(files)
    games = direct.load(states.states.PANELS[0], files)['games']
    fixed, ids = pace.practice(bank, games)
    memory = fixed.copy()
    old_rows = read(run.ARCHIVE)['rows']
    seen = {914:set(),1102:set()}
    for i,r in enumerate(trials):
        old = old_rows[i]
        assert all(r[k]==old[k] for k in ('panel', 'id', 'leg', 'lead'))
        seen[r['panel']].add(r['id'])
        assert len(memory)==r['prior']==159+i
        x = np.asarray(old['x'])
        key = x/pace.pace.vision.SCALE
        estimates = [pace.intent(h,x,mode) for h,mode in
                     zip((fixed,fixed,fixed,memory),SOURCE,strict=True)]
        np.testing.assert_array_equal(r['rates_pred'], estimates)
        f = np.array(old['f'])
        target = pace.pace.approach(pace.target.baseline(bank,f), 60*f[2], old['lead'])
        err = np.linalg.norm(np.array(estimates)-target, axis=1)
        memory.append((key, target))
        yield err.tolist()
    assert seen[914].isdisjoint(seen[1102]) and ids.isdisjoint(seen[914]|seen[1102])


def detail(r, error):
    checked(r)
    wide = bool(r['fits'])
    assert wide==(r['radius']>meeting.THRESHOLD)
    assert len(r['legal'])==(16 if wide else 4)
    if wide:
        for group in r['fits']:
            assert len(set(meeting.SETTINGS[a['setting'],1] for a in group))==3
            assert group[0]['score']==min(a['score'] for a in group)
    n = min(map(len,r['q']))
    assert n>4
    a = np.asarray(r['rates'])
    assert np.max(abs(a))<=.8
    def fields(indices):
        # Each success in this union is from one fixed tape across all heights.
        return {k:any(r[k][i] for i in indices) for k in MEASURES}
    out = []
    for i,name in enumerate(ROLES):
        j = 4+i*3 if wide else i
        if wide:
            assert np.all(a[i,:r['lead']]==a[j:j+3,:r['lead']])
            q = np.array([x[:r['lead']+1] for x in r['q']])
            assert np.all(q[i]==q[j:j+3])
        for role, index in ((name, i), (name+'_fit', j)):
            movement = motion.motion(a[index,:n],np.asarray(r['q'][index][:n])) if wide else {}
            out.append(dict(role=role, movement=movement, **fields([index])))
        out.append(dict(role=name+'_any', movement={}, **fields(range(j,j+3) if wide else [j])))
    keep = ('panel','id','leg','lead','prior')
    return dict({k:r[k] for k in keep}, wide=wide, error=error,
                scores={v['role']:v for v in out})


def delta(scores, ref):
    def gains(a,b,k):
        return sum(x[k] and not y[k] for x,y in zip(a,b,strict=True))
    return {k:[gains(scores,ref,k),gains(ref,scores,k)] for k in MEASURES}


def summary(rows):
    base = [r['scores']['wait'] for r in rows]
    roles = {}
    for name in rows[0]['scores']:
        values = [r['scores'][name] for r in rows]
        ordinary = [r['scores'][name.split('_')[0]] for r in rows]
        moved = [v['movement'] for v in values if v['movement']]
        groups = {}
        for group,mask in [('miss',[not b['hit'] for b in base]),
                           ('contact',[b['hit'] and not b['legal'] for b in base])]:
            groups[group] = {k:sum(v[k] and m for v,m in zip(values,mask,strict=True))
                             for k in MEASURES}
        means = {k:float(np.mean([m[k] for m in moved])) for k in moved[0]} if moved else {}
        roles[name] = dict(total={k:sum(v[k] for v in values) for k in MEASURES},
                           original=delta(values,base), ordinary=delta(values,ordinary),
                           motion=means, **groups)
    def errors(group):
        return np.mean([r['error'] for r in group],axis=0).tolist() if group else None
    faults = [r for r in rows if not r['scores']['wait']['hit']]
    openings = {}
    for k in ('legal','stable'):
        openings[k] = [[r['id'],r['leg'],[role for role,v in r['scores'].items() if v[k]]]
                       for r in faults if any(v[k] for v in r['scores'].values())]
    return dict(n=len(rows),wide=sum(r['wide'] for r in rows),roles=roles,
                miss=len(faults),miss_openings=openings,
                errors=errors(rows),miss_errors=errors(faults),
                lead=np.percentile([r['lead'] for r in rows],[0,50,100]).tolist())


def main():
    data = read(TRIALS)
    assert all(digest(k)==v for k,v in data['pins'].items())
    files = {TRIALS, Path(__file__), Path(motion.__file__), Path(motion.history.__file__)}
    trials = data['rows']
    errors = list(predictions(files,trials))
    rows = [detail(r,e) for r,e in zip(trials,errors,strict=True)]
    groups = {'all':rows,'914':rows[:113],'1102':rows[113:]}
    stats = {k:summary(v) for k,v in groups.items() if v}
    def better(panel):
        scores = stats[panel]['roles']
        carry = scores['carry_fit']['total']
        rivals = ('wait_fit','frozen_fit')
        return all(carry['stable']>scores[k]['total']['stable'] and
                   carry['legal']>=scores[k]['total']['legal'] for k in rivals)
    advance = len(rows)==228 and all(better(k) for k in ('914','1102'))
    native = sum(len(r['native'])+2*len(r['checked']) for r in trials)
    times = [r['solve'] for r in trials if r['fits']]
    result = dict(rows=rows,stats=stats,advance=advance,native=native,
                  warning_cpu=np.percentile(times,[50,99]).tolist(),pins=pins(files),cpu=cpu())
    with OUT.open('x') as stream:
        json.dump(result,stream,allow_nan=False,separators=(',',':'))
    print(len(rows),native,advance,cpu())


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
