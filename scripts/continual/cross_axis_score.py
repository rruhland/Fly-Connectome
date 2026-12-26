"""CL1191. Chronological signed forecasts given the commands actually issued."""
from copy import deepcopy
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import cross_axis as learner,response_span as span,hold_forecast as desk

ROOT = Path('artifacts/cl1191_cross_axis')
FIELDS = ('joint','pitch','lift')
MODES = ('ordinary','coupled','duplicate','reverse','frozen','cold')


def replay(chunks,priors,warm=0):
    models = {m:learner.Response(priors['broad'],m) for m in MODES[:3]}
    records = []
    for j,(q,u,stop,labels,predictions,contacts) in enumerate(chunks):
        x = span.design(u)
        check = dict(predictions)
        second = {i for i,_,k in contacts if k==2}
        for i in range(len(x)):
            if i in check:
                np.testing.assert_allclose(models['ordinary'].predict(x[i]),check[i],atol=1.e-9,rtol=0)
            if i:
                for k,m in models.items():
                    if k!='frozen':
                        m.update(x[i],q[i]-q[i-1])
            if j<warm or i<stop:
                continue
            if 'frozen' not in models:
                models['frozen'] = deepcopy(models['coupled'])
                models['cold'] = learner.Response(priors['cold'])
            if i+3>=len(x) or labels[i]!=labels[i+3] or labels[i][1]!='play':
                continue
            h = x[i+1:i+4]
            if not h.any():
                continue
            taps = h.sum(axis=0)
            target = q[i+3]-q[i]
            held = not h[:,:,0].any()
            outputs = {k:m.predict(taps) for k,m in models.items()}
            outputs['reverse'] = models['coupled'].predict(taps,reverse=True)
            errors = {}
            for k,y in outputs.items():
                diff = y-target
                errors[k] = [float(np.abs(diff).mean()),abs(float(diff.sum())),abs(float(diff@span.PROJECT[2]))]
            records.append(dict(offer=labels[i][0],index=i,held=held,second=i+3 in second,errors=errors))
    return records


def score(rows):
    def metrics(v):
        if not v:
            return dict(n=0)
        z = np.array([[r['errors'][k] for k in MODES] for r in v])
        return dict(n=len(v),**{k:dict(zip(FIELDS,a.tolist())) for k,a in zip(MODES,z.mean(axis=0),strict=True)})
    keys = sorted({r['offer'] for r in rows})
    per = [metrics([r for r in rows if r['offer']==key]) for key in keys]
    later = per[1:]
    drop = {f:float(np.mean(sorted(r['ordinary'][f]-r['coupled'][f] for r in later)[:-1])) for f in FIELDS}
    overall = metrics(rows)
    return dict(all=overall,first=per[0],by_offer=dict(zip(map(str,keys),per)),
                held=metrics([r for r in rows if r['held']]),omit_later=drop,
                second=metrics([r for r in rows if r['second']]),
                improved={f:all(overall['coupled'][f]<overall[k][f] for k in
                                ('ordinary','frozen','duplicate','reverse')) for f in FIELDS})


def main():
    start = process_time()
    state = span.prior.corrected.STATE
    files = {Path(__file__),ROOT/'PROTOCOL.md',state,*[Path(m.__file__) for m in
             (learner,span,span.prior,span.prior.body,desk)]}
    prior = {k:span.prior.body.prior(json.loads(state.read_text()),k) for k in ('broad','cold')}
    recording = desk.recorded()
    trials = []
    for i,(key,tape) in enumerate(desk.read(StringIO(recording))):
        assert int(key)==41+i
        q,u = [np.array([s[c] for s in tape]) for c in (2,1)]
        trials.append((q,u,0,[(i,'play')]*len(tape),[],[]))
    assert len(trials)==18
    groups = dict(practiced=replay(trials,prior,10),new=replay(trials[10:],prior))
    for name,k in (('cl1186_grip_pose_play','measured'),('cl1188_release_span','lower')):
        groups[k] = []
        for g in range(4):
            path = ROOT.parent/name/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows = [r for r in json.load(f) if r['role']==k]
            records = replay([span.data(rows)],prior)
            groups[k].extend(dict(r,offer=r['offer']+10*g) for r in records)
    scores = {k:score(v) for k,v in groups.items()}
    for k,s in scores.items():
        print(k,s['all']['n'],s['improved'])
        for m in MODES:
            print(m,np.round(list(s['all'][m].values()),4))
    data = dict(summary=scores,source=desk.SOURCE,digest=sha256(recording.encode()).hexdigest(),
                cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
