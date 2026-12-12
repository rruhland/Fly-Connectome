"""Can an earlier learned warning activate a low central stroke?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt847_projection_consensus as V
from .tt4_transfer_trial import _read,_write,_hash

W,L,A,U,D = V.W,V.W.L,V.A,V.U,V.D
ROOT = Path('artifacts/tt849_central_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('ordinary',*L.ROLES)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = V.ROOT/'summary.json'
    assert _read(src)['best']==4
    files = [Path(__file__),Path(V.__file__),Path(W.__file__),Path(L.__file__),
             src,V.PLAN,W.PLAN,L.PLAN,L.ROOT/'summary.json',L.ROOT/'rows.json.gz']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT847 gave positive nominal results outside 20 cm. Test that '
        'exact trio at cue +6 for previously excluded central sightings. '
        'Use all historical TT830 ordinary cases flagged below 1.01 m by '
        'any prequential TT830 forecast at +6. Trigger separately by each '
        'forecast. Paired nominal from cue with feedback and TT806 readout. '
        'First six active commands always ordinary. Earlier forecast counts '
        'and three opening features already seen. Only historical optically '
        'predicted risk, no live adaptation or independent evaluation.',
        gate='For native practice require >=4 net, no more than one loss, '
        'no actual paid opening lost, >=3 actual errors also repaired, '
        'baseline agreement >=85%. For learned advantage require carry '
        'passes and beats physical and reset on legal count. Advance carry '
        'in that case, otherwise physical if qualified. No threshold tuning.'))


def cases():
    alerts = {tuple(r[k] for k in ('panel','i','j','k')):r for r in _read(L.ROOT/'rows.json.gz')
              if r['pred'][2] and min(r['pred'][2])<L.CUT}
    sources = _read(L.PLAN)['sources']
    for n,i in sorted({key[:2] for key in alerts}):
        for j,p in enumerate(_read(Path(sources[n][i]))['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                r = alerts.get((n,i,j,k))
                e = c['eligibility']
                if not r or not e or e.get('slow'):
                    continue
                h = w['pre']+w['ticks'][:11]
                key = L.view(h[14]['x'])
                if key is None or abs(key[1])>.20:
                    continue
                assert r['paid']==c['legal'] and r['time']==w['t']
                yield dict(panel=n,i=i,j=j,k=k,first=r['first'],paid=r['paid'],
                    lateral=p['card']['exposure']=='lateral',pred=r['pred'][2]),h


def stats(rows):
    s = A.R.stats(rows)
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    paid = np.array([r['paid'] for r in rows])
    s['fixed'] = (~paid[:,None]&~y[:,:1]&y).sum(0).tolist()
    s['alert'] = [0]+(np.array([r['pred'] for r in rows])<L.CUT).sum(0).tolist()
    return s


def run():
    for f in (PLAN,L.PLAN,W.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    U.E.F.compiled()
    U.init()
    now = process_time()
    m = D.Motor()
    models,_,_ = W.bank(m)
    rows = []
    for r,h in cases():
        drives = W.moves(m,models,h)
        d = V.blend(drives)[1]
        d[:6] = drives[0][:6]
        a,b = [A.grade(m,h,u) for u in (drives[0],d)]
        rows.append(dict(r,grades=[a]+[b if y<L.CUT else a for y in r['pred']]))
    s = stats(rows)
    def gate(j):
        return (s['legal'][j]>=s['legal'][0]+4 and s['lost'][j]<=1 and not s['opening'][j]
                and s['fixed'][j]>=3 and s['agree']>=.85*s['n'])
    learned = gate(-1) and s['legal'][-1]>max(s['legal'][1:3])
    choice = 'carry' if learned else 'physical' if gate(1) else None
    print(s,choice)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,choice=choice,
                                   rows=rows,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
