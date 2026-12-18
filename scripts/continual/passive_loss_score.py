"""CL570. Compare causal first-impact estimates to second launch speeds."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import passive_loss as run
from .passive_loss import ROOT,hold,source,study
from .roll_memory_score import grader,check


def score(d,table):
    rd = run.Read()
    for t,(x,*_) in enumerate(d['record']['history']):
        rd.step(t,x)
        if rd.written is not None:
            break
    events = d['record']['tape']['events']
    launch = [e for e in events if e['kind']=='bounce']
    contacts = [e for e in events if e['kind']=='contact']
    result = dict(first=rd.first,written=rd.written,estimate=rd.value,
                  contacts=len(contacts),flights=len(launch),reason=d['record']['tape']['reason'])
    if len(launch)<2 or len(contacts)<2:
        return result
    assert contacts[1]['index']==launch[1]['index']==2
    if rd.written is not None:
        assert rd.written<contacts[1]['step']
    vin = -contacts[1]['incoming'][2]
    out = launch[1]['launch_vz']
    estimate = table if rd.value is None else rd.value
    guesses = dict(table=table,simple=.9,first=estimate,reverse=2*table-estimate)
    result.update(approach=vin,departure=out,second=out/vin,
                  errors={k:abs(v*vin-out) for k,v in guesses.items()})
    return result


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.split.DATA}
    files.update(Path(m.__file__) for m in (run,source,source.split,hold,study,grader,
                 grader.verify,check,check.audit,study.snapshot))
    with np.load(source.split.DATA) as data:
        f = source.split.fit(data,'split')[0,0]
    table = float((1-f)/(1+f))
    cpu = 0.
    rows = []
    for i in range(8):
        path = ROOT/f'aligned-{i}.json.gz'
        files.add(path)
        d,labels = check.audit.load(path)
        cpu += d['cpu']
        rig,angle,setting = run.condition(i)
        assert (d['rig'],d['twist'])==(rig,angle)
        assert [d['release'],d['condition']]==json.loads(json.dumps(setting))
        def capture(role,make,*args):
            return hold.transform(d['survey'],role,make,*args)
        detail = grader.diagnostic(d,labels,'aligned',capture)
        assert detail['motion'] is None
        r = dict(case=i,rig=rig,damping=i//4,**score(d,table))
        assert r['flights']==detail['flights']
        print(i,r.get('estimate'),r.get('second'),r['flights'],r['reason'])
        rows.append(r)
    measured = [r for r in rows if 'errors' in r]
    def mae(group):
        if not group:
            return {}
        return {k:float(np.mean([r['errors'][k] for r in group])) for k in group[0]['errors']}
    groups = {str(name):mae([r for r in measured if name in (r['rig'],r['damping'],'all')])
              for name in ('all','high','shifted',0,1)}
    diff = [r['errors']['table']-r['errors']['first'] for r in measured]
    paired = [max(a['errors']['first']-a['errors']['table'],b['errors']['first']-b['errors']['table'])
              for a,b in zip(rows[:4],rows[4:]) if 'errors' in a and 'errors' in b]
    without = sum(diff)-max(diff,default=0.)
    passed = len(measured)>=6 and without>0 and all(
        bool(g) and g['first']<min(g['reverse'],g['table']) for g in groups.values())
    result = dict(cpu=cpu+process_time()-start,groups=groups,table=table,passed=passed,
        paired_worst_excess=paired,without_best=without,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(table,passed,result['cpu'],groups,without,paired)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
