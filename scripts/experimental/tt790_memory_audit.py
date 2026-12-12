"""Separate timing error, choice turnover and whole-trajectory retention."""
from pathlib import Path
from statistics import mean
from time import process_time
import sys
from . import tt786_fresh_clock as M
from .tt4_transfer_trial import _read,_write,_hash

X,C,H = M.X,M.C,M.C.H
ROOT = Path('artifacts/tt790_memory_audit')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','cold','reset','locked','positive','negative','uniform','analytic')


def archives():
    return [[C.path('carry',i) for i in range(24)],
            [X.path('transfer',i) for i in range(24)],
            [M.path('carry',i) for i in range(24)]]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(a.__file__) for a in (X,C,H,M,M.R)]
    files += [Path(__file__),C.PLAN,X.PLAN,M.PLAN,*sum(archives()[:2],[])]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Follow-up on unchanged TT786 primary, proposed while the panel was running '
        'after observing identical scores for carry and cold over the first 20. Feed all '
        'shadow clocks the same public TT775, TT783 and TT786 trace in that order. Test '
        'before each update. Reset cold once entering TT786, reset another per game and '
        'lock after TT783. Wins-only, faults-only and uniform clocks refit the entire stream. '
        'Report early sample efficiency, timing MAE, trigger changes vs actual decisions. '
        'Use earlier TT775 and TT783 streams after subsequent learning. Enumerate games '
        'where freezing the clock at later checkpoints would change any slow activation. '
        'Time and activation sole online policy outputs from memory. No counterfactual '
        'award after a choice change. No game qualification.',
        gate='Seek lower MAE on first 50 TT786 examples and overall vs cold, better than '
        'both wins-only and faults-only on the slow TT767 subset and no more than 10% '
        'relative rise in MAE on either previous set vs its own end. Distinguish agreement '
        'with earlier decisions from physical retention. Never infer game gains from MAE.'))


def evaluate(m,v,i,j):
    x = v['clock']
    est,use = m.predict(x['x'])
    assert x['target'] is not None
    return dict(i=i,j=j,error=abs(est-x['target']),changed=use!=x['use'],slow=H.L.trigger(x['x']))


def metrics(rows):
    def error(group):
        return mean(r['error'] for r in group) if group else None
    slow = [r for r in rows if r['slow']]
    changes = [[r['i'],r['j']] for r in rows if r['changed']]
    return dict(n=len(rows),mae=error(rows),slow=len(slow),tail=error(slow),
        early=error([r for r in rows if r['j']<5]),first=error([r for r in rows if r['j']==0]),
        blocks=[error(rows[a:b]) for a,b in ((0,10),(10,50),(50,200),(200,None))],
        first50=error(rows[:50]),changes=changes,unchanged_games=24-len(set(i for i,j in changes)))


def progressive(role,groups):
    m = H.Clock('carry' if role in ('locked','reset','cold') else role)
    rows,states = [],[]
    for a,group in enumerate(groups):
        if a==2 and role=='cold':
            m = H.Clock('carry')
        for i,z in enumerate(group):
            if role=='reset':
                m = H.Clock('carry')
            if role=='carry':
                assert z['start']==m.state()
            for j,v in enumerate(z['trace']):
                x = v['clock']
                if a==2:
                    rows.append(evaluate(m,v,i,j))
                if role=='carry':
                    assert m.predict(x['x'])==(x['pred'],x['use'])
                if not (a==2 and role=='locked'):
                    m.update(x['x'],x['target'],v['legal'])
            if role=='carry':
                assert z['end']==m.state()
        states.append(m.state())
    return metrics(rows),states


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    start = process_time()
    groups = [[_read(f) for f in paths] for paths in archives()]
    assert all(z['index']==i and z['protocol']==_hash(M.PLAN) and not z['donor'] and z['complete']
               for i,z in enumerate(groups[2]))
    scores,retained = {},{}
    for role in ROLES:
        scores[role],states = progressive(role,groups)
        print(role,scores[role]['mae'],scores[role]['first50'],scores[role]['tail'],
              len(scores[role]['changes']))
        if role=='carry':
            for a,group in enumerate(groups[:2]):
                retained[a] = []
                for state in states[a:]:
                    m = H.Clock('carry',state)
                    r = metrics([evaluate(m,v,i,j) for i,z in enumerate(group) for j,v in enumerate(z['trace'])])
                    retained[a].append(r)
                    print('retained',a,state['n'],r['mae'],r['unchanged_games'])
    s = scores['carry']
    faster = all(s[k]<scores['cold'][k] for k in ('mae','first50'))
    both = s['tail']<min(scores[k]['tail'] for k in ('positive','negative'))
    stable = all(r[-1]['mae']<=1.1*r[0]['mae'] for r in retained.values())
    print(faster,both,stable)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),scores=scores,retained=retained,
        faster=faster,both=both,stable=stable,files=[_hash(f) for f in archives()[-1]],cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
