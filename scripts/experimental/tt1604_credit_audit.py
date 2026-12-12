"""Read actual public credit in order and compare matched live opportunities."""
from pathlib import Path
from unittest.mock import patch
from itertools import product
import sys
import numpy as np
from . import tt1605_new_learning as F
from .tt4_transfer_trial import _read,_write,_hash
G,V,W = F.G,F.G.V,F.G.W
ROOT = Path('artifacts/tt1604_credit_audit')


def learner(mode):
    with np.load(G.BANK) as f:
        return V.Values(f['x'],f['y'],mode)


def history(m):
    return [[q.tolist(),k,d] for q,k,d in m.memory]


def replay(games,mode,center):
    m = learner(mode)
    visits = []
    with np.load(G.BANK) as f:
        bank = dict(f)
    with np.load(G.U.T.DATA) as f:
        limits = f['limits']
    for i,g in enumerate(games):
        assert g['start']['credit_updates']==history(m)
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                t = w['ticks']
                e = c['eligibility'] or {}
                if not k or len(t)<=6 or t[6]['x'] is None or t[6]['x'][4]>=-.85:
                    assert 'program' not in e
                    continue
                q = G.U.A.key(t[:7],center)[1]
                a = m.choose(q)
                assert np.array_equal(q,e['estimate']) and e['program']==a
                if a:
                    u = G.gesture(t[:7],limits,bank,a)
                    start = w['t']+6
                    n = min(len(u),len(t)-6)
                    np.testing.assert_allclose(np.array(p['actions'][start:start+n])[:,:5],u[:n],atol=1.e-12,rtol=0)
                visits.append(dict(i=i,j=j,k=k,launch=p['card']['id'],action=a,legal=c['legal']))
                m.feedback(q,a,c['legal'])
        assert g['end']['credit_updates']==history(m)
    return visits


def collect(folder,mode):
    path = folder/mode
    with patch.object(G,'ROOT',folder),G.study(mode):
        games,summary = W.collect('fixed')
    assert _hash(path/'protocol.json')==_read(path/'fixed.json')['protocol']
    summary['protocol'] = _hash(path/'protocol.json')
    summary['visits'] = replay(games,mode,_read(path/'protocol.json')['fixed'])
    return games,summary


def differences(a,b):
    result = []
    for i,(g,h) in enumerate(zip(a,b,strict=True)):
        assert G.H.H.base.opening(g)==G.H.H.base.opening(h)
        for j,(p,r) in enumerate(zip(g['points'],h['points'])):
            if p['actions']==r['actions']:
                assert p['events']==r['events']
                continue
            assert p['shot']==r['shot']
            t = next(l for l,(x,y) in enumerate(zip(p['actions'],r['actions'])) if x!=y)
            k = max(l for l,w in enumerate(p['windows']) if w['t']<=t)
            u,v = p['windows'][k],r['windows'][k]
            n = t-u['t']
            assert u['t']==v['t'] and u['pre']==v['pre'] and u['ticks'][:n+1]==v['ticks'][:n+1]
            pair = [pt['credit'][k] for pt in (p,r)]
            paid = [c['legal'] for c in pair]
            result.append(dict(i=i,j=j,k=k,launch=p['card']['id'],tick=n,
                actions=[(c['eligibility'] or {}).get('program') for c in pair],
                paid=paid,net=int(paid[0])-int(paid[1]),total=g['returns']-h['returns']))
            break
        else:
            assert g['returns']==h['returns'] and len(g['points'])==len(h['points'])
    return result


def ablate(games):
    prior = [c for g in games[:2] for pt in g['points'] for c in pt['credit'] if 'estimate' in (c['eligibility'] or {})]
    assert len(prior)==3 and [c['legal'] for c in prior]==[True,False,False]
    pt = games[2]['points'][0]
    assert pt['card']['id']==11157 and games[1]['points'][-1]['card']['id']==9198
    q = np.array(pt['credit'][1]['eligibility']['estimate'])
    out = []
    for keep in product([False,True],repeat=3):
        m = learner('online')
        for c,allow in zip(prior,keep,strict=True):
            e = c['eligibility']
            if allow:
                m.feedback(np.array(e['estimate']),e['program'],c['legal'])
        out.append(dict(keep=list(keep),pick=m.choose(q),scores=m.predict(q)[[0,17]].tolist()))
    return out


def report(label):
    ROOT.mkdir(exist_ok=True)
    old = label=='historical'
    assert old or label=='new'
    folder,modes = (G.ROOT,G.MODES) if old else (F.ROOT,F.MODES)
    data,summary = {},{}
    for mode in modes:
        data[mode],summary[mode] = collect(folder,mode)
    if old:
        with G.F.study():
            data['prior'],summary['prior'] = W.collect('prior')
    changes = {k:differences(data['online'],v) for k,v in data.items() if k!='online'}
    stats = {k:v['stats'] for k,v in summary.items()}
    a,b = stats['online'],stats['prior']
    net = {k:sum(v['net'] for v in rows) for k,rows in changes.items()}
    ok = (not old and net['prior']>=2 and net['frozen']>0 and a['median']>=b['median']
          and a['zeros']<=b['zeros'] and summary['online']['rate']>=.99
          and all(a['total']>stats[k]['total'] for k in changes))
    s = dict(audit=_hash(Path(__file__)),summary=summary,changes=changes,net=net,
             ablation=ablate(data['online']) if old else None,passed=ok)
    _write(ROOT/f'{label}.json',s)
    print(stats,net,ok,changes)


if __name__=='__main__':
    report(sys.argv[1])
