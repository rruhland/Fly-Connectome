"""CL1192. Reconstruct posterior odds and grade matched movement windows."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_evidence as learner,cross_axis_score as pilot
from .cross_axis_score import span,desk

ROOT = Path('artifacts/cl1192_body_evidence')
MODES = (*learner.SOURCES,'adaptive','reverse','uniform','frozen')


def check(state,prior,xx,xy):
    odds = []
    for k,p in learner.combine(prior).items():
        w = np.array(p['mean'])
        inv = np.linalg.inv(p['P'])
        precision = inv+xx
        diff = xy-xx@w
        step = np.linalg.solve(precision,diff)
        np.testing.assert_allclose(state.models[k].w,w+step,atol=1.e-9,rtol=0)
        logdet = np.linalg.slogdet(precision)[1]-np.linalg.slogdet(inv)[1]
        loss = w@xx@w-2*w@xy-diff@step
        odds.append(-.5*(logdet+loss/learner.STEP**2))
    np.testing.assert_allclose(odds-odds[0],state.logp-state.logp[0],atol=1.e-7,rtol=0)


def replay(chunks,prior,warm=0):
    state = learner.Evidence(prior)
    xx,xy = np.zeros((24,24)),np.zeros(24)
    records = []
    frozen = None
    for j,(q,u,stop,labels,predictions,contacts) in enumerate(chunks):
        x = span.design(u)
        second = {i for i,_,k in contacts if k==2}
        for i in range(len(x)):
            if i and x[i].any():
                y = q[i]-q[i-1]
                a = state.models['table'].features(x[i])
                xx += a.T@a
                xy += a.T@y
                state.observe(x[i],y)
            if j<warm or i<stop:
                continue
            if frozen is None:
                frozen = state.weights()['table'].copy()
                check(state,prior,xx,xy)
            if i+3>=len(x) or labels[i]!=labels[i+3] or labels[i][1]!='play':
                continue
            h = x[i+1:i+4]
            if not h.any():
                continue
            w = dict(state.weights(),frozen=frozen)
            a = state.models['table'].features(h.sum(axis=0))
            diff = np.array([a@w[k] for k in MODES])-(q[i+3]-q[i])
            errors = np.stack([abs(diff).mean(axis=1),abs(diff.sum(axis=1)),abs(diff@span.PROJECT[2])],axis=1)
            records.append(dict(offer=labels[i][0],index=i,held=not h[:,:,0].any(),second=i+3 in second,
                                errors=dict(zip(MODES,errors.tolist(),strict=True)),
                                odds=learner.probabilities(state.logp).tolist()))
        check(state,prior,xx,xy)
    return records


def metrics(rows):
    if not rows:
        return dict(n=0)
    data = np.asarray([[r['errors'][k] for k in MODES] for r in rows])
    p = np.asarray([r['odds'] for r in rows])
    return dict(n=len(rows),weight=p.mean(axis=0).tolist(),
                **{m:dict(zip(pilot.FIELDS,v.tolist())) for m,v in zip(MODES,data.mean(axis=0),strict=True)})


def summary(rows,first):
    return dict(all=metrics(rows),first=metrics([r for r in rows if r['offer'] in first]),
                later=metrics([r for r in rows if r['offer'] not in first]),
                held=metrics([r for r in rows if r['held']]),second=metrics([r for r in rows if r['second']]),
                end=rows[-1]['odds'])


def main():
    start = process_time()
    src = pilot.ROOT/'results.json'
    archive = json.loads(src.read_text())
    state = span.prior.corrected.STATE
    files = {Path(__file__),Path(learner.__file__),ROOT/'PROTOCOL.md',src,*map(Path,archive['pins'])}
    initial = {k:span.prior.body.prior(json.loads(state.read_text()),k) for k in ('broad','cold')}
    recording = desk.recorded()
    assert sha256(recording.encode()).hexdigest()==archive['digest']
    trials = []
    for i,(_,tape) in enumerate(desk.read(StringIO(recording))):
        q,u = [np.array([s[c] for s in tape]) for c in (2,1)]
        trials.append((q,u,0,[(i,'play')]*len(tape),[],[]))
    results = dict(practiced=summary(replay(trials,initial,10),[10]),new=summary(replay(trials[10:],initial),[10]))
    for name,k in (('cl1186_grip_pose_play','measured'),('cl1188_release_span','lower'),('cl1190_hand_prompt','cue')):
        group = []
        for g in range(4):
            path = ROOT.parent/name/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows = [r for r in json.load(f) if r['role']==k]
            for r in replay([span.data(rows)],initial):
                group.append(dict(r,offer=r['offer']+10*g))
        results[k] = summary(group,[0,10,20,30])
    for key,v in results.items():
        if key!='cue':
            for f in pilot.FIELDS:
                assert abs(v['all']['table'][f]-archive['summary'][key]['all']['ordinary'][f])<1.e-8
        for group in (('all','first','later') if key in ('practiced','new') else ('all','second')):
            m = v[group]
            print(key,group,m['n'],np.round(m['weight'],2),np.round([m[k]['lift'] for k in MODES],3))
    checks = {}
    for k in MODES[1:5]:
        contacts = [v['second'] for v in results.values() if v['second']['n']]
        real = [results[b][f] for b in ('practiced','new') for f in ('all','first')]
        checks[k] = dict(contacts=all(r[k]['lift']<r['table']['lift'] for r in contacts),
                         recorded=all(r[k]['lift']<=1.05*r['table']['lift'] for r in real))
        if k=='adaptive':
            checks[k]['specific'] = all(r[k]['lift']<min(r[m]['lift'] for m in ('reverse','uniform'))
                                        for r in contacts+real)
    data = dict(summary=results,checks=checks,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(checks,data['cpu'])


if __name__=='__main__':
    main()
