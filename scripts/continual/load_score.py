"""Evaluate small informed changes and transfer of a learned preference."""
import json
from pathlib import Path
import numpy as np
from .load_response import ROOT, ACTIONS, JOBS, read, digest, audit

RAPID = np.arange(61)
OTHER = np.arange(61,203)


def load(slot):
    info = read(ROOT/f'{slot}.json')
    assert all(digest(k)==v for k,v in info['pins'].items())
    role,b = JOBS[slot]
    assert info['job']==[role,b]
    src,_ = audit.load(role)
    with np.load(ROOT/f'{slot}.npz') as f:
        d = dict(f)
    for key in ['win','stress']:
        np.testing.assert_array_equal(d[key][:,0],src[key][:,b])
    assert not (d['stress']&~d['win'][:,:,None]).any()
    assert np.isfinite(d['encoder']).all()
    assert np.all((d['approach'][:,:,18]==0)|(d['approach'][:,:,0]*60>8.))
    return d,info['cpu']


def compare(y,ids,j):
    old = y[ids,0]
    new = y[ids,j] if j is not None else y[ids].any(1)
    return dict(n=int(new.sum()),net=int(new.sum()-old.sum()),
                gained=ids[new&~old].tolist(),lost=ids[old&~new].tolist())


def trials(d):
    result = {}
    for label,ids in [('rapid',RAPID),('other',OTHER)]:
        result[label] = {}
        for j,action in enumerate((*ACTIONS,'any')):
            pick = j if j<len(ACTIONS) else None
            result[label][action] = dict(legal=compare(d['win'],ids,pick),
                                         paired=compare(d['stress'].all(-1),ids,pick))
    return result


def preferences(training):
    """Inputs are nominal practice awards for both loads only."""
    assert training.shape==(2,len(OTHER),len(ACTIONS))
    counts = training.sum(1)
    return counts.argmax(1),int(counts.sum(0).argmax())


def assess(y,z,b):
    original,changed = trials(y),trials(z)
    informed = {}
    for action in (('positive','earlier') if b==0 else ('negative','later')):
        passes = all(changed[l][action]['paired']['net']>=n and
                     changed[l][action]['legal']['net']>=0 for l,n in [('rapid',3),('other',5)])
        informed[action] = passes and any(original[l][action]['paired']['net']<0
                                          for l in ('rapid','other'))
    picks,common = preferences(np.stack([v['win'][OTHER] for v in (y,z)]))
    policies = {}
    for rule,(j,k) in dict(separate=picks,shared=[common,common],ordinary=[0,0]).items():
        first,second = ACTIONS[j],ACTIONS[k]
        policies[rule] = dict(picks=[first,second],**{key:original['rapid'][first][key]['n']
                        +changed['rapid'][second][key]['n'] for key in ('legal','paired')})
    p = policies['separate']
    passed = len(set(p['picks']))>1 and all(p['paired']>=v['paired']+3 and p['legal']>=v['legal']
                                          for v in [policies['ordinary'],policies['shared']])
    return dict(original=original,changed=changed,informed=informed,policies=policies,learned=passed,
                advance=passed or any(informed.values()))


def report():
    cases,cpu = zip(*(load(i) for i in range(4)))
    return dict(clamp=assess(*cases[:2],0),stand=assess(*cases[2:],1),
                trials=int(sum(d['win'].size+2*d['win'][:,1:].sum() for d in cases)),
                cpu=sum(cpu),script=digest(Path(__file__)),
                inputs={str(i):digest(ROOT/f'{i}.json') for i in range(4)})


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['cpu'],out['trials'])
    for fixture in ('clamp','stand'):
        f = out[fixture]
        print(fixture,f['informed'],f['policies'],f['learned'])
        for role in ('original','changed'):
            for panel,m in f[role].items():
                print(role,panel,[(d['legal']['n'],d['paired']['n']) for d in m.values()])
