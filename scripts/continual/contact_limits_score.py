"""Reissue CL332 commands and audit changes from the equivalent CL313 prefix."""
from pathlib import Path
import numpy as np
from . import contact_limits as job
from .contact_limits import ROOT,source,motor,_read,_write,digest


def outcome(events,sign):
    won = next((e for e in events if e['kind']=='legal_return' and e['side']==1),None)
    side = 0 if not won else 1 if won['location'][0]>=0 else -1
    return dict(hit=any(e['kind']=='contact' and e['side']==1 for e in events),
                legal=bool(won),target=side==sign)


def compare(rows):
    def delta(a,b):
        return [[r['launch'],r['leg']] for r in rows if r[a]['legal'] and not r[b]['legal']]
    summary = {k:{q:sum(r[k][q] for r in rows) for q in ('hit','legal','target')} for k in ('old','revised')}
    return dict(**summary,saved=delta('revised','old'),lost=delta('old','revised'))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm,actor = body.Arm(),motor.Motor(False)
    stride,lo,hi = actor.limits[:,:5]
    files = {Path(__file__)}
    rows,times = [],[]
    cpu = 0.
    for slot in range(2):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        src = [r for k in (2*slot,2*slot+1) for r in _read(source.ROOT/f'case-{k}.json.gz')['rows']]
        for r,old in zip(d['rows'],src,strict=True):
            assert all(r[k]==old[k] for k in ('leg','launch'))
            req = old['request']
            factual = old['trials'][0]
            h = factual['h']
            target = job.goal(actor,arm,h,req)
            ref = np.array(h['ref'])
            first = None
            for i,(q,sent,ns) in enumerate(r['history']):
                u = job.command(arm,actor.limits,np.array(q),ref,target,i)
                np.testing.assert_array_equal(u,sent)
                assert abs(u).max()<=.8
                ref = np.clip(ref+stride*u,lo,hi)
                if i<min(46,int(np.ceil(req['clock']+2))):
                    times.append(ns)
                    if first is None and not np.array_equal(sent,factual['u'][i]):
                        first = i
            if first is None:
                assert r['events']==factual['events']
            oldout,newout = (outcome(z['events'],req['sign']) for z in (factual,r))
            assert oldout['legal']==bool(factual['side']) and oldout['hit']==factual['hit']
            rows.append(dict(launch=r['launch'],leg=r['leg'],divergence=first,old=oldout,revised=newout))
    assert len(rows)==17
    first,later = [compare([r for r in rows if bool(r['leg'])==b]) for b in (False,True)]
    passed = not first['lost'] and len(later['saved'])-len(later['lost'])>=2
    return dict(first=first,later=later,rows=rows,cpu=cpu,passed=passed,
                step_ms=(np.percentile(times,[50,99,100])/1.e6).tolist(),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'],d['step_ms'])
    print(d['first'],d['later'])
