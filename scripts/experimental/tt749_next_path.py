"""Separate the ball and body pathways from a previous stroke to the next return."""
from multiprocessing import get_context
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt678_followup_bank as H, tt743_tolerated_movement as R
from .tt4_transfer_trial import _read,_write,_hash

B,U = R.T,R.U
ROOT = Path('artifacts/tt749_next_path')
PLAN = ROOT/'protocol.json'
S = H.credit.archive


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    files = [Path(__file__),Path(H.__file__),Path(H.credit.__file__),Path(R.__file__),Path(B.__file__),
             B.BANK,B.PLAN,S.PAIRS/'protocol.json',*sorted(S.PAIRS.glob('branch-*.json.gz'))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use all 32 TT582 previous-stroke interventions and four paired TT478 futures. '
        'Order the two paid strokes by TT664 last visible outbound depth minus absolute '
        'lateral coordinate. On the next receive, cross the two public incoming streams '
        'with the two actual public body prefixes. TT742 rolling command and TT670 model '
        'on all four combinations, same feedback. Retain native TT553 outcomes separately. '
        'Report gain for better previous setup keeping body fixed, gain for corresponding '
        'body keeping flight fixed. Cluster by original root. No actual counterfactual '
        'games or causal claim about the rolling controller in native physics.',
        gate='To prioritize previous-stroke placement for TT742 require >=6 net per 128 '
        'mean gains through the ball and positive ball gains on more roots than negative. '
        'Prioritize recovery posture only for >=6 absolute net through the body. Otherwise '
        'focus on current-receipt control. Report both widths.'))


def extract(v):
    t = v['target']
    assert t['legal'] and t['powered'] and t['next_legal'] is not None
    j = v['outcomes'][0]['public_index']
    d = v['placements']['delivered'][j]
    assert d['near_landed']==t['next_legal']
    full = v['public_suffix']
    k = next(i for i,r in enumerate(full) if d['far_contact']['step']<=r['t'] and H.onset(r['x']))
    h = full[k-14:k+11]
    assert len(h)==25 and all(r['x'][4]<-.85 for r in h[14:])
    assert not d['near_contact'] or h[-1]['t']<d['near_contact']['step']
    return dict(setup=H.credit.setup(full)['setup'],paid=t['next_legal'],h=h)


def cross(ball,body):
    return [dict(x=a['x'],q=b['q'],ref=b['ref']) for a,b in zip(ball,body,strict=True)]


def pairs():
    for c in _read(S.PAIRS/'protocol.json')['cases']:
        i = c['index']
        for j in range(4):
            vs = [_read(S.PAIRS/f'branch-{i:02}-{m}-{j}.json.gz') for m in S.MODES]
            assert vs[0]['seed']==vs[1]['seed'] and vs[0]['target']['incoming']==vs[1]['target']['incoming']
            a,b = sorted(map(extract,vs),key=lambda z:z['setup'])
            assert a['setup']!=b['setup']
            yield dict(i=i,j=j,width=c['width'],parent=c['parent_id'],setup=[a['setup'],b['setup']],
                       stock=[a['paid'],b['paid']]),[a['h'],b['h']]


def effects(rows,legal):
    flight = np.diff(legal.mean(2),axis=1).ravel()
    pose = np.diff(legal.mean(1),axis=1).ravel()
    def stats(v):
        net = v.reshape(-1,4).sum(1)
        return dict(net=float(net.sum()),plus=int(sum(net>0)),minus=int(sum(net<0)))
    return dict(n=len(rows),stock=np.sum([r['stock'] for r in rows],0).tolist(),
                counts=legal.sum(0).tolist(),ball=stats(flight),body=stats(pose),
                switched_ball=int(np.sum(legal[:,0]!=legal[:,1])),
                switched_body=int(np.sum(legal[:,:,0]!=legal[:,:,1])))


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    p = B.Policy()
    tasks,rows = [],[]
    for c,h in pairs():
        rows.append(c)
        for a in h:
            d = p.build(a[14:])[2:3]
            tasks.extend((cross(a,b),d) for b in h)
    assert len(rows)==128
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        y,cpu = zip(*pool.map(R.trial,tasks,chunksize=2))
    v = np.stack(y).reshape(-1,2,2,3)
    ok = v[:,:,:,1].astype(bool)
    stats = effects(rows,ok)
    for w in sorted({r['width'] for r in rows}):
        use = [r['width']==w for r in rows]
        stats[w] = effects([r for r in rows if r['width']==w],ok[use])
    b = stats['ball']
    stats.update(placement=b['net']>=6 and b['plus']>b['minus'],recovery=abs(stats['body']['net'])>=6,
                 prep=prep,cpu=sum(cpu))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,rows=rows,grades=v.tolist()))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
