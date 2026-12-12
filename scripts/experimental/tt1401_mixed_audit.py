"""Native reissue, paired credits and the cost of replacing known strokes."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1400_mixed_block as X, tt1397_block_witness as W, tt1185_switch_audit as M
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1401_mixed_audit')
ROLES = {'prior':X.B,'fixed':X}


def first(a,b):
    assert X.H.H.base.opening(a)==X.H.H.base.opening(b)
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        if p['actions']==q['actions']:
            assert p['events']==q['events']
            continue
        t = next(i for i,(u,v) in enumerate(zip(p['actions'],q['actions'])) if u!=v)
        for k,(w,v) in enumerate(zip(p['windows'],q['windows'])):
            d = t-w['t']
            if not 0<=d<len(w['ticks']):
                continue
            same = (w['t']==v['t'] and p['shot']==q['shot'] and p['card']==q['card'] and
                    w['pre']==v['pre'] and w['ticks'][:1+d]==v['ticks'][:1+d])
            c,e = p['credit'][k],q['credit'][k]
            return dict(j=j,k=k,offset=d,prior=c['legal'],fixed=e['legal'],same=same,
                        block=bool((e['eligibility'] or {}).get('low_block')))
        raise AssertionError('First command difference outside approach')
    assert len(a['points'])==len(b['points'])
    return None


def check():
    ROOT.mkdir(exist_ok=True)
    sources = [Path(__file__),Path(W.__file__),Path(M.__file__),Path(X.__file__),X.PLAN]
    results,games = {},{}
    for role,mod in ROLES.items():
        s = mod.ROOT/f'{role}.json'
        receipt = _read(s)
        sources.extend([s,mod.PLAN])
        refs,active,choices = [],[],[]
        for i,g,f in W.roster(role):
            refs.append(g)
            sources.append(f)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    x = w['ticks'][0]['x']
                    selected = bool((c['eligibility'] or {}).get('low_block'))
                    fires = X.H.M.D.left(x)
                    if role=='prior':
                        assert not selected
                    if fires:
                        active.append(dict(i=i,j=j,k=k,paid=c['legal'],onset=x,selected=selected))
                    if selected:
                        assert fires
                        choices.append([i,j,k,c['legal']])
        grades = M.summarize(M.records(refs))
        results[role] = dict(stats=receipt['stats'],grade=grades,active=active,choices=choices,
                             answered=receipt['coverage']['answered'],rate=receipt['coverage']['reply_rate'])
        games[role] = refs
    audit = _read(ROOT/'fixed.json')
    sources.append(ROOT/'fixed.json')
    assert audit['checker']==_hash(Path(W.__file__))
    assert [r['source'] for r in audit['points']]==[
        _hash(f) for _,g,f in W.roster('fixed') for pt in g['points']]
    rows = [dict(i=i,first=first(a,b),scores=[a['returns'],b['returns']])
            for i,(a,b) in enumerate(zip(*games.values(),strict=True))]
    matches = [r['first'] for r in rows if r['first'] and r['first']['same'] and r['first']['block']]
    net = sum(int(r['fixed'])-int(r['prior']) for r in matches)
    a,b = [r['stats'] for r in results.values()]
    passed = (net>=2 and b['total']>a['total'] and b['zeros']<=a['zeros'] and
              b['median']>=a['median'] and results['fixed']['rate']>=.99)
    out = dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sources},
               results=results,rows=rows,net=net,passed=passed)
    _write(ROOT/'summary.json',out)
    print(rows,net,passed)


def run(action):
    with (patch.multiple(W,ROOT=ROOT,ROLES=ROLES),patch.object(X.H.H,'S',X.B.S)):
        if action=='replay':
            W.witness('fixed')
        else:
            assert action=='check'
            check()


if __name__=='__main__':
    for action in sys.argv[1:]:
        run(action)
