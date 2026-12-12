"""Examine prior, untouched TT836 clearance predictions on TT850."""
from pathlib import Path
from time import process_time
import sys
from . import tt836_clearance_memory as H, tt850_mixed_consensus as X
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt867_clearance_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,H,H.H,H.N,X.M)]
    files += [Path(__file__),X.PLAN,H.PLAN,H.ROOT/'summary.json',X.ROOT/'summary.json']
    files += [X.path(n,i,'trio') for n in range(2) for i in range(12)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT836 final optical height fit held fixed on TT850 trio, '
        'first 30 opportunities of each historical game. TT835 original '
        '1.06 m and radius below 70 mm. Known two net opening failures '
        'on 3006 and 11475 and one downward miss. Assess whether the '
        'learned estimate transfers to the new motor and mixed decks. '
        'No new physics or credit. Report base without fit separately.',
        gate='Both net opening misses detected, at most four paid opening '
        'alerts. Only then seek native confirmation. No threshold tuning.'))


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    t = process_time()
    memory = H.Memory('observe',_read(H.ROOT/'summary.json')['ends'][-1])
    m = X.M.Motor()
    rows = []
    for n in range(2):
        for i in range(12):
            for j,p in enumerate(_read(X.path(n,i,'trio'))['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if p['opening_count']+k>=30:
                        break
                    e = c['eligibility']
                    r = dict(n=n,i=i,j=j,k=k,assignment=p['card']['id'],paid=c['legal'],
                             first=p['opening_count']+k==0,expected=None,base=None,radius=None)
                    if e and not e.get('slow'):
                        m.policy.read(0,w['ticks'][0]['x'])
                        a,b = w['ticks'][9:11]
                        x,body = b['x'],(b['q'],a['q'],b['ref'])
                        d,obs = m.readout(X.J.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                        assert obs=={k:v for k,v in e.items() if k!='clock'}
                        z = H.estimate(m,memory,x,*body,d)
                        for key in ('base','expected','radius'):
                            r[key] = float(z[key])
                    rows.append(r)
    stats = {}
    assert sum(r['first'] for r in rows)==24
    for key in ('expected','base'):
        active = [r for r in rows if r[key] is not None and r[key]<H.H.CUT and r['radius']<.07]
        stats[key] = dict(total=len(active),faults=sum(not r['paid'] for r in active),
            opening=sum(r['first'] and r['paid'] for r in active),
            misses=[r['assignment'] for r in active if r['first'] and not r['paid']])
    v = stats['expected']
    ok = {3006,11475}<=set(v['misses']) and v['opening']<=4
    print(stats,ok,[r for r in rows if r['first'] and not r['paid']])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,cpu=process_time()-t,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
