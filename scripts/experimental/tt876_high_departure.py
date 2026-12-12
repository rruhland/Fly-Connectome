"""Test whether a high, long departure can be detected before contact."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt865_return_transfer as D, tt834_net_margin as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt876_high_departure')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (D,D.X.M,H,H.B,H.B.H.C,H.D.N.W)]
    files += [Path(__file__),D.PLAN,D.ROOT/'summary.json',H.B.H.MODEL]
    files.extend(D.path(n,i) for n in range(4) for i in D.INDICES if i%2)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT865 lateral first 30 attempts per start. Earlier examination '
        'of actual post-contact samples found four of five long misses with '
        'late optical net height >1.35 m and estimated depth >1.31 m. Test '
        'the same joint warning on TT834 and TT808 forecasts of the issued '
        'TT848 motor at cue +10. No later observations at decision. Historical '
        'probe only, no changes to commands.',
        gate='Require >=4 long faults with <=10 paid alerts. Otherwise drop '
        'the loft cap without any native runs or threshold changes.'))


def estimate(m,w,e):
    if not e or e.get('slow') or (e.get('route') or {}).get('use'):
        return
    m.policy.read(0,w['ticks'][0]['x'])
    a,b = w['ticks'][9:11]
    x,body = b['x'],(b['q'],a['q'],b['ref'])
    d,note = m.readout(D.J.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
    assert note=={k:v for k,v in e.items() if k not in ('route','clock')}
    _,path,off,_ = H.D.N.W.feature(m,x,*body,d)
    z = H.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    net,depth = H.forecast(x,z),H.B.estimate(x,z)[0]
    return dict(net=net,depth=depth,radius=float(np.linalg.norm(off)),warn=net>1.35 and depth>1.31)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    now = process_time()
    m = D.X.M.Motor()
    rows = []
    for n in range(4):
        for i in D.INDICES[1::2]:
            g = _read(D.path(n,i))['physical']
            for j,q in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(q['windows'],q['credit'],strict=True)):
                    if q['opening_count']+k>=30:
                        break
                    a = estimate(m,w,c['eligibility'])
                    reason = None if c['legal'] else q['events'][-1]['reason']
                    rows.append(dict(n=n,i=i,j=j,k=k,paid=c['legal'],reason=reason,estimate=a))
    long = [r for r in rows if r['reason']=='long_past_endline']
    flagged = [r for r in rows if r['estimate'] and r['estimate']['warn']]
    count = sum(r in flagged for r in long)
    cost = sum(r['paid'] for r in flagged)
    print(len(rows),len(long),len(flagged),count,cost,long)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,long=len(long),detected=count,
        paid=cost,advance=count>=4 and cost<=10,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
