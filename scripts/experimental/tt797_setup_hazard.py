"""Does the earlier placement signal still precede faults with the current motor?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt786_fresh_clock as F, tt749_next_path as B, tt762_visual_consequence as V
from .tt4_transfer_trial import _read,_hash,_write
from .tt_rally_credit import rally_outcomes

ROOT = Path('artifacts/tt797_setup_hazard')
PLAN = ROOT/'protocol.json'
KEYS = ('setup','central','deep','projected','speed')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (B,V,F,B.H.credit)]
    files += [Path(__file__),B.PLAN,B.ROOT/'summary.json',F.PLAN,F.ROOT/'summary.json',
              *[F.path('carry',i) for i in range(24)]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Earlier TT664 and TT749 associated a deep and central placement with '
        'a more playable next arrival on older motors. Test this fixed ranking on all '
        'legal answered TT786 returns with a subsequent receipt in the same point. '
        'Use public outgoing history, no serve or later continuation as a return. '
        'Compare within each complete streak the outgoing score before a fault to all '
        'scores before a win. Give each mixed streak equal weight, stratify by width. '
        'Additional diagnostics centrality, last depth, early projected depth and '
        'longitudinal speed. Retain missing packets. Historical observational analysis.',
        gate='Pursue setup credit if mean matched ordering >=.65 for setup across mixed '
        'games and >=.60 lateral, with >=8 eligible lateral games. No claim that changing '
        'a stroke will preserve the current point or cause the next win.'))


def collect():
    result = []
    for i in range(24):
        _,g = F.resolve('carry',i)
        for j,p in enumerate(g['points']):
            offers = rally_outcomes(p['events'])
            assert len(offers)==len(p['windows'])
            for k,o in enumerate(offers):
                if not o['powered']:
                    continue
                assert o['legal'] and k+1<len(offers)
                w = p['windows'][k]
                vals = dict.fromkeys(KEYS)
                packets = w.get('outgoing',[])
                sight = [x for t,x in packets if x[4]>.85 and x[1]>0]
                if sight:
                    x = sight[-1]
                    vals.update(setup=x[1]-abs(x[0]),central=-abs(x[0]),deep=x[1])
                y = V.target(packets)
                if y is not None:
                    vals['projected'] = float(y[1])
                    vals['speed'] = next(x[4] for t,x in packets if -.55<=x[1]<=-.2 and x[4]>.85 and x[2]>.78)
                result.append(dict(i=i,j=j,k=k,exposure=p['card']['exposure'],
                                   legal=offers[k+1]['legal'],**vals))
    return result


def rank(rows,key):
    mixed = []
    for i in sorted({v['i'] for v in rows}):
        v = [r for r in rows if r['i']==i and r[key] is not None]
        win,miss = [[r[key] for r in v if r['legal']==a] for a in [True,False]]
        if not win or not miss:
            continue
        assert len(miss)==1
        diff = np.array(win)-miss[0]
        mixed.append(dict(i=i,fault=miss[0],wins=len(win),avg=float(np.mean(win)),
                          rank=float(np.mean((diff>0)+.5*(diff==0)))))
    x = np.array([r['rank'] for r in mixed])
    return dict(mixed=len(x),missing=sum(r[key] is None for r in rows),
                ordering=float(np.mean(x)) if len(x) else None,
                above=int(sum(x>.5)),below=int(sum(x<.5)),rows=mixed)


def run():
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    start = process_time()
    rows = collect()
    assert len(rows)==830
    groups = {}
    for group in ('all','compact','lateral'):
        data = [v for v in rows if group=='all' or v['exposure']==group]
        groups[group] = {k:rank(data,k) for k in KEYS}
        print(group,len(data),[(k,v['mixed'],v['missing'],v['ordering']) for k,v in groups[group].items()])
    a,b = groups['all']['setup'],groups['lateral']['setup']
    ok = b['mixed']>=8 and a['ordering']>=.65 and b['ordering']>=.60
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),groups=groups,rows=rows,advance=ok,cpu=process_time()-start))
    print('advance',ok)


if __name__=='__main__':
    globals()[sys.argv[1]]()
