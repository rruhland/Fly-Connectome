"""Write TT1241 summary after the physical runner rejected a NumPy boolean."""
from pathlib import Path
import numpy as np
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1241_early_center')
PLAN = ROOT/'protocol.json'


def run():
    p=_read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows=[]
    for i,r in enumerate(_read(ROOT.parent/'tt1240_early_forecast/summary.json')['rows']):
        if r['study'] in (957,969,994):
            continue
        row=dict(i=i,study=r['study'],launch=r['launch'],leg=r['leg'],active=i in p['selected'],
                 legal=[r['paid']]*len(p['roles']))
        if row['active']:
            path=ROOT/f'case-{i:03}.json.gz'
            z=_read(path)
            assert z['protocol']==_hash(PLAN) and z['i']==i
            row.update(digest=_hash(path),legal=[v['legal'] for v in z['results']],
                       hit=[v['hit'] is not None for v in z['results']])
        rows.append(row)
    stats={}
    for label in ('rapid','other'):
        subset=[r for r in rows if (r['study']>=1187)==(label=='rapid')]
        awards=np.array([r['legal'] for r in subset])
        stats[label]=dict(n=len(subset),changed=sum(r['active'] for r in subset),
                          wins=awards.sum(0).tolist(),saved=(awards&~awards[:,:1]).sum(0).tolist(),
                          lost=(~awards&awards[:,:1]).sum(0).tolist())
    a,b=stats['rapid'],stats['other']
    totals=np.add(a['wins'],b['wins'])
    ok=(a['saved'][3]>=2 and b['saved'][3]>=1 and not a['lost'][3]+b['lost'][3]
        and totals[3]>max(totals[1],totals[4]))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),report=_hash(Path(__file__)),rows=rows,stats=stats,
                                    advance=bool(ok)))
    print(stats,ok)


if __name__=='__main__':
    run()
