"""CL660. Check shot-level credit and complete native games."""
from pathlib import Path
from time import process_time
import numpy as np
from . import departure_credit as job,moving_forecast_score as audit
from .departure_credit import ROOT,ROLES,live


def trace(games,k,cutoff):
    memory = job.Memory()
    rows = []
    for i,g in enumerate(games):
        if k=='restart':
            memory = job.Memory()
        for j,r in enumerate(g['requests']):
            a = r['lesson']
            key = np.r_[r['choice']['f'],r['choice']['key']]
            assert len(memory.keys)==a['n']
            assert a['amount']==(1. if k=='full' else memory.read(key))
            row = dict(start=i,leg=j,**a)
            if 'won' not in a:
                assert i==len(games)-1 and j==g['returns']
            else:
                assert a['won']==(j<g['returns'])
                assert a['target']==job.teach(a['amount'],cutoff,a['speed'],a['won'])
                if k!='full':
                    memory.write(key,a['target'])
            rows.append(row)
    return dict(rows=rows,readable=sum(r.get('speed') is not None for r in rows),
                increases=sum(r.get('target') is not None and r['target']>r['amount'] for r in rows),
                applied=sum(r['amount']>0 for r in rows),peak=max(r['amount'] for r in rows))


def report():
    start = process_time()
    files = audit.sources(ROOT)|{Path(__file__),Path(job.__file__)}
    vector,cutoff = job.training(files)
    cpu = 0.
    games,summary,details = {},{},{}
    for i,k in enumerate(ROLES):
        games[k],cost = audit.verify(ROOT,k,i,files,body='frozen')
        cpu += cost
        s = summary[k] = audit.describe(games[k])
        h = details[k] = trace(games[k],k,cutoff)
        print(k,s['scores'],s['total'],s['median'],{f:v for f,v in h.items() if f!='rows'})
    games['frozen'],_ = audit.verify(live.ROOT,'frozen',live.ROLES.index('frozen'),files)
    summary['frozen'] = audit.describe(games['frozen'])
    contrasts = {k:audit.contrast(games,'online',k) for k in (*ROLES[1:],'frozen')}
    assert contrasts['restart']['rows'][0]['change'] is None
    passed = (contrasts['restart']['passed'] and contrasts['frozen']['passed'] and
              min(contrasts[k]['delta'] for k in ('reverse','full'))>0 and
              any(v['material'] for v in contrasts['restart']['rows']) and details['online']['increases']>0)
    audit.save(ROOT,files,start,cpu,vector=vector.tolist(),cutoff=cutoff,summary=summary,details=details,
               contrasts=contrasts,passed=passed)


if __name__=='__main__':
    report()
