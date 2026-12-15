"""CL177. Conditional decisions and counterfactual ceilings in CL156."""
from pathlib import Path
from time import process_time
import numpy as np
from . import delayed_strike as agent,unseen_choices_score as source
from .delayed_strike import early,upright,ROOT,MODES
from .unseen_choices_score import _read,_write,digest,review


def train(p):
    bank = {k:agent.Skill(p['estimate'],p['onset'],p['state'],p['launch'],p['outcome'][:,:,0],k)
            for k in MODES}
    y = p['outcome'][:,:,0]
    fixed = y[np.arange(len(y)),p['fixed']]
    return bank,early.Memory(p['estimate'],np.c_[y,fixed])


def actions(bank,original,cue,estimate,onset,state):
    fixed = 3*int(upright.active(cue))+int(upright.active(onset))
    prev = original.predict(estimate)
    picks = dict(rule=fixed,frozen=prev if prev!=early.RULE else fixed)
    decisions = {name:m.prepare(cue,estimate) for name,m in bank.items()}
    for name,m in bank.items():
        for key,p in [(name,decisions[name]),('same_'+name,decisions['full'])]:
            f = None if name in ('commit','no_update') else onset
            arm = None if name in ('commit','no_body') else state[p]
            picks[key] = 3*p+m.strike(p,estimate,f,arm)
    return picks


def evaluate(d,ix,choices):
    y = d['outcome'][ix]
    n = len(y)
    idx = np.arange(n)
    a = {k:v[ix] for k,v in choices.items()}
    assert np.array_equal(a['rule'],d['fixed'][ix])
    assert np.array_equal(a['full'],a['same_full'])
    def score(awards):
        g = {k:awards[idx,v] for k,v in a.items()}
        for k in ('rule','full','commit'):
            g[k+'_ceiling'] = awards.reshape(n,3,3)[idx,a[k]//3].any(1)
        g['ceiling'] = awards.any(1)
        return {k:dict(count=int(v.sum()),vs_rule=review.diff(v,g['rule']),
                       full_vs=review.diff(g['full'],v)) for k,v in g.items()}
    nominal,stable = score(y[:,:,0]),score(y.all(2))
    passed = (nominal['full']['count']>=nominal['commit']['count']+2 and
              nominal['full']['count']>nominal['rule']['count'] and
              nominal['full']['count']>=nominal['frozen']['count'] and
              stable['full']['count']>=stable['commit']['count'])
    return dict(n=n,passed=passed,nominal=nominal,stable=stable,
                changed={k:int((v!=a['full']).sum()) for k,v in a.items()},
                prep_changed={k:int((v//3!=a['full']//3).sum()) for k,v in a.items()})


def report():
    p,d,_,files = source.load()
    files.update(Path(k.__file__) for k in (agent,upright,early,review,source))
    files.update([Path(__file__),ROOT/'PROTOCOL.md',source.ROOT/'results.json'])
    start = process_time()
    bank,original = train(p)
    rows = [actions(bank,original,*v) for v in zip(d['cue'],d['estimate'],d['onset'],d['state'])]
    choices = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    panels = [evaluate(d,d['group']==g,choices) for g in (0,1)]
    cpu = process_time()-start
    check = _read(source.ROOT/'results.json')
    for g,r in enumerate(panels):
        assert r['nominal']['frozen']['count']==check['panels'][g]['roles']['frozen']['nominal']['won']
    return dict(panels=panels,passed=all(p['passed'] for p in panels),cpu=cpu,
                actions={k:v.tolist() for k,v in choices.items()},
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for g in r['panels']:
        print(g['passed'],g['changed'])
        print({k:[v['count'],g['stable'][k]['count']] for k,v in g['nominal'].items()})
