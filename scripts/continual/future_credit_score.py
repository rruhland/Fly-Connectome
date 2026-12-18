"""CL459. Score a held-launch opening preference from paired native outcomes."""
from pathlib import Path
import sys
import numpy as np
from . import future_credit as experiment
from .future_credit import ROOT,ROLES,original as base


def choose(features,ids,sign,original,opposite,depth=2,shuffle=False):
    x = np.column_stack((np.ones(len(features)),features/base.motor.SCALE[:6]))
    reward = sign*(np.minimum(original,depth)-np.minimum(opposite,depth))
    predictions = []
    for row,uid in zip(x,ids,strict=True):
        mask = ids!=uid
        a,y = x[mask],reward[mask]
        if shuffle:
            y = np.random.default_rng(459).permutation(y)
        reg = np.diag([0.]+[1.]*6)
        predictions.append(row@np.linalg.solve(a.T@a+reg,a.T@y))
    return np.array(predictions)


def summary(v,ref):
    a,b = (v>=1),(v>=2)
    return dict(total=int(sum(v)),median=float(np.median(v)),best=int(max(v)),zeros=int(sum(~a)),
                first=int(sum(a)),second=int(sum(b)),score=int(sum(a)+sum(b)),
                halves=[int(sum(g)) for g in np.array_split(b,2)],
                saved=[int(sum((v>=k)&(ref<k))) for k in (1,2)],
                lost=[int(sum((v<k)&(ref>=k))) for k in (1,2)],values=v.tolist())


def evaluate(features,ids,sig,ref,opp,neutral):
    rows = dict(original=ref,opposite=opp,neutral=neutral,
                plus=np.where(sig>0,ref,opp),minus=np.where(sig<0,ref,opp))
    predictions = {}
    for name,depth,shuffle in [('credit',2,False),('immediate',1,False),('shuffle',2,True)]:
        pred = choose(features,ids,sig,ref,opp,depth,shuffle)
        predictions[name] = pred.tolist()
        rows[name] = np.where(pred*sig<0,opp,ref)
    s = {k:summary(v,ref) for k,v in rows.items()}
    a,b = s['credit'],s['original']
    passed = (a['zeros']<=b['zeros'] and all(x>y for x,y in zip(a['halves'],b['halves']))
              and all(s[k]['score']<a['score'] for k in rows if k!='credit'))
    return dict(scores=s,predictions=predictions,passed=passed,
                ceiling=int(sum(np.minimum(2,np.maximum(ref,opp)))))


def live_stats(games):
    earned = replied = resets = 0
    times = []
    for g in games:
        n = 0
        for p in g['points']:
            assert p['opening_count']==n
            times.extend(p['times'])
            paid = [e for e in p['events'] if e['kind']=='legal_return']
            replied += max(0,sum(e['side']==-1 for e in paid)-1)
            if p['reason']!='arm_fault':
                resets += 1
            n = p['closing_count']
        assert g['returns']==n
        earned += n
    t = np.asarray(times)*1.e-6
    return dict(earned=earned,replied=replied,resets=resets,ticks=len(t),
                late=int(sum(t[:,0]>1000/60)),p99_ms=np.percentile(t,99,axis=0).tolist())


def main():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(experiment.__file__)}
    def read(path):
        files.add(path)
        d = base._read(path)
        assert all(base.digest(k)==h for k,h in d['pins'].items())
        return d
    def pair(root,role,slot):
        data = read(root/role/f'live-{slot}.json.gz')
        witness = read(root/role/f'replay-{slot}.json')
        assert len(data['games'])==len(witness['proofs'])==24
        assert all(g['complete'] and g['returns']==p[-1]['count']['closing']
                   for g,p in zip(data['games'],witness['proofs'],strict=True))
        return data['games'],data['cpu']+witness['cpu']
    ref,_ = pair(base.ROOT,'fixed',1)
    opp,c = pair(ROOT,ROLES[0],0)
    zero,d = pair(ROOT,ROLES[1],1)
    motor = base.game.game.motor
    observer = motor.Motor(False).observer
    ids,features,sig,first = [],[],[],[]
    for group in zip(ref,opp,zero,strict=True):
        g = group[0]
        r = g['requests'][0]
        t = r['tick']
        sig.append(r['sign'])
        p = g['points'][0]
        ids.append(p['card']['id'])
        x = p['obs'][t][1]
        f = observer.predict(*motor.cam.features(x))
        assert r['clock']==60*f[2]
        features.append(f)
        ticks = []
        for h in group[1:]:
            s = h['requests'][0]
            q = h['points'][0]
            assert (r['sign'],t)==(s['sign'],s['tick'])
            assert p['shot']==q['shot'] and p['card']==q['card']
            j = next((j for j,(a,b) in enumerate(zip(p['actions'],q['actions'])) if a!=b),None)
            assert j is not None and j>=t and p['obs'][:j+1]==q['obs'][:j+1]
            ticks.append(j-t)
        first.append(ticks)
    arrays = [np.array([g['returns'] for g in games]) for games in (ref,opp,zero)]
    result = evaluate(np.stack(features),np.array(ids),np.array(sig),*arrays)
    result.update(native=[live_stats(g) for g in (ref,opp,zero)],ids=ids,features=np.stack(features).tolist(),sign=sig,delay=first,cpu=c+d,
                  pins={str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files})
    base._write(ROOT/'results.json',result)
    for k,v in result['scores'].items():
        print(k,*(v[j] for j in ('total','median','zeros','best','first','second','score','halves','saved','lost')))
    print(result['passed'],result['ceiling'],result['cpu'])


if __name__=='__main__':
    main()
