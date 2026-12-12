"""Native paired test of added coverage beyond the earlier wide-only motor."""
from pathlib import Path
from unittest.mock import patch
import sys

from . import tt788_combined as M, tt771_residual_library as L
from .tt4_transfer_trial import _read,_write,_hash

W,C,X = M.W,M.C,M.X
ROOT = Path('artifacts/tt789_extended_reach')
PLAN = ROOT/'protocol.json'


def proposal(m,w):
    a,b = w['ticks'][9:11]
    x,q,prev,ref = b['x'],b['q'],a['q'],b['ref']
    d,e = m.readout(W.P.Memory('frozen'),x,q,prev,ref,m.policy.read(10,x)[0][10:])
    k,path = L.context(m,x,q,prev,ref,d)
    action = 1 if k['r']>=.07 else 2 if k['depth']>3.3 else 0
    if not action or (W.flagged(x) and (k['r']>.08 or k['depth']>3.3)):
        return None
    return d,e,L.repair(m,k,path,action),dict(role='reach' if action==1 else 'brake',features=k)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (L,M,W,W.P,W.V,W.V.N,C,X)]
    files += [Path(__file__),W.P.H.MODEL,L.PLAN,L.ROOT/'summary.json',M.PLAN]
    tasks = []
    m = W.P.Motor()
    for panel,name in enumerate(M.ROSTERS):
        for i in range(24):
            f = M.baseline(name,i)
            files.append(f)
            for j,pt in enumerate(_read(f)['points']):
                legs = []
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    if pt['opening_count']+k>=30 or c['eligibility'].get('slow'):
                        continue
                    a = proposal(m,w)
                    if a is not None:
                        assert a[1]=={key:v for key,v in c['eligibility'].items() if key!='clock'}
                        legs.append(k)
                if legs:
                    tasks.append(dict(file=str(f),parent=24*panel+i,panel=name,i=i,point=j,legs=legs,
                        cost=pt['windows'][legs[-1]]['t']+400*len(legs)))
    _write(PLAN,dict(jobs=W.V.assign(tasks),
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use TT772 simple control with TT758 priority on overlaps. Test only newly '
        'covered opportunities on ordinary TT775 and TT783 first 30 arm attempts in each '
        'streak. Every original plus and minus matched suffix. Preserve assigned launch '
        'and issued prefix, reproduce base through departure, reissue each altered tape. '
        'TT771 practice results and historical failure census both seen. Width-free rule '
        'centers above or at 70 mm predicted offset else brakes above 3.3 m forecast range. '
        'No early count or outcome in action. Sample restricted for efficiency.',
        gate='Per action require >=3 net, <=1 lost win, no loss at opening, no negative '
        'panel and >=2 above opposite. Stop if both actions fail. No full game claim.'))
    print('points',len(tasks),'trials',sum(len(t['legs']) for t in tasks),flush=True)


def branch(m,pt,k):
    # Clock is audited in the source game. The original decoder checks motor fields.
    row = pt['credit'][k]
    e = {key:v for key,v in row['eligibility'].items() if key!='clock'}
    credit = list(pt['credit'])
    credit[k] = dict(row,eligibility=e)
    r = original(m,dict(pt,credit=credit),k)
    r.update(first=k==0 and not pt['opening_count'])
    return r


original = W.branch


def report():
    p = W.check()
    files = [ROOT/W.V.path(c).name for c in sum(p['jobs'],[])]
    trials = [_read(f) for f in files]
    for z,c in zip(trials,sum(p['jobs'],[]),strict=True):
        assert z['source']==c and z['protocol']==_hash(PLAN) and c['legs']==[v['leg'] for v in z['rows']]
    rows = [dict(r,panel=t['source']['panel']) for t in trials for r in t['rows']]
    result = {}
    for action in ('reach','brake'):
        v = [r for r in rows if r['role']==action]
        def stats(v):
            s = W.stats(v,False)
            del s['advance']
            return s
        s = stats(v)
        s['panels'] = {k:stats([r for r in v if r['panel']==k]) for k in M.ROSTERS}
        s['opening'] = stats([r for r in v if r['first']])
        a,b,c = s['legal']
        s['advance'] = (b>=a+3 and b>=c+2 and s['lost'][1]<=1 and s['opening']['lost'][1]==0
                        and all(d['legal'][1]>=d['legal'][0] for d in s['panels'].values()))
        result[action] = s
    print(result)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=result,files={f.name:_hash(f) for f in files},
        cpu=sum(t['cpu'] for t in trials)))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,decode=proposal,branch=branch):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
