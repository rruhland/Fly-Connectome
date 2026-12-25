"""CL1109. Does a change in departure tell us how the next challenge changes?"""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import flight_context as tapes, reply_effect as exit_model, stroke_risk as risk

ROOT = Path('artifacts/cl1109_reply_contrast')
PRACTICE = ((909,'carry','unit'),(914,'carry','reset'),(930,'original','carry'))
TEST = ((1102,'original','inward'),(1099,'same','opposite'))
ROLES = ('carry','fixed','cold','shifted','zero')


def contrast(g,h,score):
    for point,(a,b) in enumerate(zip(g['points'],h['points'])):
        assert a['card']==b['card']
        if a['actions']==b['actions']:
            assert a['obs']==b['obs']
            continue
        t = next(k for k,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v)
        assert a['obs'][:t+1]==b['obs'][:t+1]
        # Body compensation can start before the first observation of the serve.
        j = max(0,sum(o[0] for o in a['obs'][:t+1])-1)
        pair = [p['placements']['delivered'] for p in (a,b)]
        if any(len(d)<=j for d in pair):
            return dict(point=point,tick=t,status='no_delivery')
        for key in ('far_contact','near_bounce','target'):
            assert pair[0][j][key]==pair[1][j][key]
        record = dict(point=point,leg=j,tick=t)
        if not all(d[j]['near_landed'] for d in pair):
            return dict(record,status='not_both_legal')
        if min(a['offers'],b['offers'])<=j+1:
            return dict(record,status='no_reply')
        record['matched_target'] = pair[0][j+1]['target']==pair[1][j+1]['target']
        readings = []
        for game,p,d in zip((g,h),(a,b),pair):
            prev = game['points'][:point]
            idx = j+sum(q['offers'] for q in prev)
            offset = sum(len(q['obs']) for q in prev)
            r,nxt = game['requests'][idx:idx+2]
            start,end = r['tick']-offset,nxt['tick']-offset
            assert t<end
            i,x = exit_model.crossing(o[1] for o in p['obs'][start:end])
            if x is None:
                return dict(record,status='missing')
            assert start+i>=t
            f = np.array(nxt['choice']['f'])
            fault = not any(o[0] for o in p['obs'][end+1:])
            assert fault==(not d[j+1]['near_landed'])
            readings.append(dict(exit=x.tolist(),cue=f.tolist(),fault=fault,
                risk=score(f,np.array(p['obs'][end][3]))))
        return dict(record,status='paired',readings=readings)
    assert len(g['points'])==len(h['points']) and g['returns']==h['returns']
    return dict(status='same')


def example(r):
    a,b = r['readings']
    x = np.subtract(b['exit'],a['exit'])/exit_model.SCALE
    y = np.r_[np.subtract(b['cue'],a['cue'])/risk.memory.SCALE,b['risk']-a['risk']]
    return x,y


def predict(pairs,x,role):
    if not pairs or role=='zero':
        return np.zeros(7)
    a,b = map(np.stack,zip(*pairs))
    if role=='shifted':
        b = np.roll(b,len(b)//2,axis=0)
    return x@np.linalg.solve(np.eye(6)+a.T@a,a.T@b)


def evaluate(prior,rows):
    current = []
    for r in rows:
        x,y = example(r)
        r['pred'] = {}
        for k in ROLES:
            train = prior if k=='fixed' else current if k=='cold' else prior+current
            r['pred'][k] = predict(train,x,k).tolist()
        current.append((x,y))


def summarize(rows):
    truth = np.stack([example(r)[1] for r in rows])
    faults = np.array([int(b['fault'])-int(a['fault']) for a,b in (r['readings'] for r in rows)])
    def correct(x):
        return int((x*faults>0).sum())
    d = dict(n=len(rows),matched=sum(r['matched_target'] for r in rows),
             disagreements=int(abs(faults).sum()),cue_correct=correct(truth[:,-1]))
    errs = {}
    for k in ROLES:
        pred = np.array([r['pred'][k] for r in rows])
        e = np.square(pred-truth)
        errs[k] = e[:,-1]
        d[k] = dict(cue_rmse=float(np.sqrt(e[:,:6].mean())),risk_mse=float(e[:,-1].mean()),
                    correct=correct(pred[:,-1]))
    d['passed'] = bool(d['disagreements'] and 3*d['carry']['correct']>=2*d['disagreements'])
    for k in ('zero','shifted'):
        delta = errs[k]-errs['carry']
        value = float(delta.sum()-delta.max())
        d[k]['gain_without_best'] = value
        if value<=0 or errs['carry'].sum()>.9*errs[k].sum():
            d['passed'] = False
    return d


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,risk.engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (body,tapes,risk,risk.study,risk.spatial,risk.spatial.fit,
                 risk.memory,risk.engine,risk.study.prior,exit_model))
    arm,shift = body.Arm(),risk.engine.load_shift()
    bank,excluded,_ = risk.study.prior.training(files)
    fixed = risk.load(risk.ROOT/'results.json',files)['previous']
    def score(f,ref):
        gap = risk.radius(bank,arm,shift,ref,f)
        return risk.predict(fixed,f,gap,'fixed')
    prior,records,tests,stats = [],[],[],{}
    seen = set()
    for key in PRACTICE+TEST:
        n,a,b = key
        panel = []
        for i,(g,h) in enumerate(zip(tapes.read(n,a,files),tapes.read(n,b,files),strict=True)):
            ids = {p['card']['id'] for p in g['points']+h['points']}
            assert not ids.intersection(seen|set(excluded))
            seen.update(ids)
            row = dict(study=n,game=i,**contrast(g,h,score))
            records.append(row)
            if row['status']=='paired':
                panel.append(row)
        print(n,len(panel),flush=True)
        if key in PRACTICE:
            prior.extend(map(example,panel))
        else:
            evaluate(prior,panel)
            tests.extend(panel)
            stats[str(n)] = summarize(panel)
    stats['all'] = summarize(tests)
    print(stats['all'])
    risk.worker._write(ROOT/'results.json',dict(rows=records,stats=stats,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):risk.digest(f) for f in files}))


if __name__=='__main__':
    main()
