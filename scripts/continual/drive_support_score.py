"""CL1701. Historical evidence for the CL1532 steady drive."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from resource import getrusage,RUSAGE_CHILDREN
from time import process_time

import numpy as np

from . import drive_support as study, arrival_skill_alternative as cycle, hold_forecast as logs
from .drive_support import STEP, Support, Intervals, shape, summarize, score

ROOT = Path('artifacts/cl1701_drive_support')
LOCK = '77087beaafd1d731556f7b9f204cb736553d4983f8f1eb1e4118d07369715fa4'
SMALL = cycle.ROOT/'results.json'
LONG = cycle.ROOT/'alternating.json'
REPLAY = ROOT.parent/'cl1693_response_trial'


def cpu():
    c = getrusage(RUSAGE_CHILDREN)
    return process_time()+c.ru_utime+c.ru_stime


def check_cost():
    if cpu()>68:
        raise TimeoutError('Stop at CPU ceiling')


def public():
    raw = logs.recorded()
    traces,env = [],{}
    for name,u,q,read,ack in shape.records(raw):
        u,q = np.rint(u/STEP),np.rint(q/STEP)
        env[name] = study.envelope(u)
        traces.append(Intervals.active(name,u,q,read,ack))
    assert [int(t.name) for t in traces]==list(range(41,59))
    return raw,traces,env


def test_records(histories, grow=False):
    donors = histories[:10]
    support = Support(donors)
    rows,turns = [],[]
    for case in histories[10:]:
        check_cost()
        rec = support.assess(case)
        rows.append(rec)
        v = case.measured[:,0]
        for j in range(1,len(v)):
            if min(abs(v[j]),abs(v[j-1]))>=2 and v[j]*v[j-1]<0:
                turns.append(dict(id=case.name,index=j,held=not bool(case.command[j].any()),
                                  before=v[j-1],after=v[j],distances=rec['rows'][j]))
        if grow:
            donors.append(case)
            support = Support(donors)
    assert len(turns)==6
    return dict(records=rows,turns=turns,summary=summarize(rows),
                firstFive=score([s for r in rows for s in r['rows'][:5]]),
                later=score([s for r in rows for s in r['rows'][5:]]),
                reversals=score([r['distances'] for r in turns]))


def repeating(support):
    gains = {r['seed']:np.array(r['params'][31:58]).reshape(3,9)
             for r in json.loads(cycle.PREFIX.read_bytes())['rows']}
    motions = [r for r in json.loads(SMALL.read_bytes())['rows'] if r['model']=='filtered']
    for group in json.loads(LONG.read_bytes())['rows']:
        motions.extend(dict(seed=group['seed'],**r) for r in group['long'])
    assert len(motions)==52
    results = []
    for mode in ('point','window'):
        for r in motions:
            check_cost()
            z = r[mode]
            u = np.asarray(z['pitch']).T
            assert len(u)==r['period'] and abs(cycle.required(len(u),.62)-r['weak'])<1.e-10
            seq = study.periodic(str(r['seed']),u,gains[r['seed']])
            assert np.max(abs(seq.command))<8.00001
            assert np.max(abs(seq.command-np.roll(seq.command,1,axis=0)))<4.00001
            result = support.assess(seq)
            result.update(mode=mode,period=len(u),phase=z['phase'],ratio=z['best']/r['weak'])
            results.append(result)
    summaries = {'all':summarize(results)}
    for mode in ('point','window'):
        subset = [r for r in results if r['mode']==mode]
        seeds = sorted({r['id'] for r in subset})
        best = [max((r for r in subset if r['id']==s),key=lambda r:r['ratio']) for s in seeds]
        summaries[mode] = dict(all=summarize(subset),six=summarize([r for r in subset if r['period']==6]),
                               best=summarize(best),periods=[r['period'] for r in best])
    return dict(records=results,summary=summaries)


def simulation(support,files):
    records = []
    for g in range(4):
        path = REPLAY/f'erase-{g}.json.gz'
        files.append(path)
        for r in json.loads(gzip.decompress(path.read_bytes())):
            if r['level'] is None:
                continue
            check_cost()
            active = [s for s in r['trace'] if s['started'] and not s['stopped']]
            assert len(active)>1
            u = np.array([s['issued'][1:4] for s in active])-r['prefix']['origin'][1:4]
            q = np.array([s['encoder'] for s in active])
            seq = Intervals.active(str(r['seed']),u/STEP,(q-q[0])/STEP)
            assert np.max(np.abs(seq.command)) < 8.00001
            records.append(support.assess(seq))
    assert len(records)==24
    return dict(records=records, summary=summarize(records),
                firstFive=score([s for r in records for s in r['rows'][:5]]))


def main():
    files = [ROOT/'PROTOCOL.md',SMALL,LONG,cycle.PREFIX,Path(__file__),
             *(Path(m.__file__) for m in (study,cycle,shape,logs))]
    assert sha256(files[0].read_bytes()).hexdigest()==LOCK
    raw,histories,env = public()
    data = dict(envelope=env)
    support = Support(histories)
    for name,run in [('frozen',lambda:test_records(histories)),
                     ('growing',lambda:test_records(histories,True)),
                     ('cycles',lambda:repeating(support)),('active',lambda:simulation(support,files))]:
        try:
            data[name] = run()
        except TimeoutError:
            data['truncated'] = name
            break
        print(name,cpu(),data[name]['summary']['all'],flush=True)
    files = {p.resolve().relative_to(Path.cwd()) for p in files}
    pins = {str(f):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    pins[logs.SOURCE] = sha256(raw.encode()).hexdigest()
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(pins=pins,cpu=cpu(),**data),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
