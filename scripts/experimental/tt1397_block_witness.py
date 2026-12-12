"""Compare the first changes and independently verify all TT1395 and TT1396 points."""
from pathlib import Path
import sys
from . import tt1396_marked_block as F, tt1188_switch_witness as W, tt1302_left_audit as U
from .tt4_transfer_trial import _hash,_read,_write

H = F.H
ROOT = Path('artifacts/tt1397_block_witness')
ROLES = {'prior':H,'fixed':F}


def roster(role):
    mod = ROLES[role]
    p = _read(mod.PLAN)
    s = _read(mod.ROOT/f'{role}.json')
    state = p['start']
    assert s['protocol']==_hash(mod.PLAN)
    for i,h in zip(p['indices'],s['files'],strict=True):
        f = mod.ROOT/f'{role}-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        assert g['start']==state and g['protocol']==s['protocol'] and g['complete']
        state = g['end']
        H.H.S.check_game(g)
        yield i,g,f


def witness(role):
    ROOT.mkdir(exist_ok=True)
    S = H.G.S
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    rows = []
    with (S.C.speed.fast_court(),W.W.court(ready) as (a,_),H.T.course(a),H.H.S.enabled(a),
          S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for i,g,f in roster(role):
            count = 0
            for pt in g['points']:
                record = W.replay(a,pt,count)
                count = record['count']['closing']
                rows.append(dict(i=i,source=_hash(f),**record))
            assert count==g['returns'] and rows[-1]['count']['reason']=='arm_fault'
    _write(ROOT/f'{role}.json',dict(checker=_hash(Path(__file__)),points=rows,
           commands=sum(r['steps'] for r in rows),contacts=sum(r['contacts'] for r in rows)))


def compare():
    rows = []
    results = {}
    sources = [Path(__file__),Path(W.__file__),Path(U.__file__)]
    for role,mod in ROLES.items():
        witness_file = ROOT/f'{role}.json'
        report = mod.ROOT/f'{role}.json'
        s = _read(report)
        v = _read(witness_file)
        sources.extend([witness_file,report,mod.PLAN])
        assert v['checker']==_hash(Path(__file__))
        receipts = iter(v['points'])
        approaches,active = [],[]
        for i,g,f in roster(role):
            sources.append(f)
            for j,pt in enumerate(g['points']):
                assert next(receipts)['source']==_hash(f)
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    use = H.M.D.left(w['ticks'][0]['x'])
                    assert bool((c['eligibility'] or {}).get('low_block'))==(role=='fixed' and use)
                    if use:
                        active.append([i,j,k,c['legal']])
                    if k:
                        approaches.append(U.metric.approach(pt,f,j,k))
        assert next(receipts,None) is None
        results[role] = dict(stats=s['stats'],answered=s['coverage']['answered'],
            rate=s['coverage']['reply_rate'],commands=v['commands'],contacts=v['contacts'],
            active=active,counts=U.summarize(approaches))
    for (i,a,_),(j,b,_) in zip(roster('prior'),roster('fixed'),strict=True):
        assert i==j and H.H.base.opening(a)==H.H.base.opening(b)
        first = None
        for t,(p,q) in enumerate(zip(a['points'],b['points'])):
            if p['actions']==q['actions']:
                assert p['events']==q['events']
                continue
            for k,(w,u) in enumerate(zip(p['windows'],q['windows'])):
                m = u['t']
                if not H.M.D.left(u['ticks'][0]['x']):
                    continue
                same = (m==w['t'] and u['pre']==w['pre'] and u['ticks'][0]==w['ticks'][0]
                        and p['actions'][:m]==q['actions'][:m] and p['shot']==q['shot'])
                first = dict(j=t,k=k,same=same,prior=p['credit'][k]['legal'],fixed=q['credit'][k]['legal'])
                break
            break
        rows.append(dict(index=i,first=first,scores=[a['returns'],b['returns']]))
    matched = [r['first'] for r in rows if r['first'] and r['first']['same']]
    net = sum(int(r['fixed'])-int(r['prior']) for r in matched)
    score = [r['scores'] for r in rows]
    prior,fixed = [list(x) for x in zip(*score)]
    passed = (net>=2 and sum(fixed)>sum(prior) and fixed.count(0)<=prior.count(0)
              and results['fixed']['rate']>=.99)
    print(score,net,passed)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
        for f in sources},rows=rows,results=results,net=net,passed=passed))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
