"""CL285. Measure the information in a wrist action using paired alternatives."""
from pathlib import Path
from time import process_time
import numpy as np
from . import wrist_switch_score as old,tool_contrast_score as practice,tool_memory as model
from .wrist_switch_score import digest,_read,_write,SHIFTS

ROOT = Path('artifacts/cl285_wrist_odds')


def paired(trials):
    checks = {}
    for kind in ('compensated','same_sign'):
        rows = []
        for s in (1,2):
            changed,neutral = trials[s],trials[0]
            j,k = (SHIFTS.index(-SHIFTS[s]),0) if kind=='compensated' else (0,s)
            a,b = changed['approach'][:,j],neutral['approach'][:,k]
            y,z = changed['award'][:,j],neutral['award'][:,k]
            both = (a[:,18]==1)&(b[:,18]==1)
            gap = a[both,14]-b[both,14]+SHIFTS[s]*practice.job.STEP
            cos = np.sum(a[both,7:10]*b[both,7:10],axis=1)
            angle = np.rad2deg(np.arccos(np.clip(cos,-1.,1.)))
            rows.append(dict(n=len(y),legal=int(((y!=0)==(z!=0)).sum()),award=int((y==z).sum()),
                  contacts=int(both.sum()),residual_mrad=np.percentile(abs(gap)*1000,[50,90]).tolist(),
                  face_degrees=np.percentile(angle,[50,90]).tolist()))
        checks[kind] = rows
    return checks


def evidence(distribution,sign,side):
    valid = distribution[sign]
    neutral = distribution[0]
    information = float(valid@np.log(valid/neutral))
    odds = float(np.log(valid[side+1]/neutral[side+1]))
    success = float(np.log((1-valid[1])/(1-neutral[1]))) if side else odds
    return np.array([information,odds,success,odds-success])


def category(rows):
    if not rows:
        return dict(n=0)
    values = np.stack([v[3] for v in rows])
    predicted,actual,legal,direction = values.mean(0).tolist()
    return dict(n=len(rows),predicted=predicted,actual=actual,legal=legal,direction=direction,
                favors=int((values[:,1]>0).sum()),against=int((values[:,1]<0).sum()))


def split(rows):
    return dict(all=category(rows),wins=category([v for v in rows if v[2]]),
        faults=category([v for v in rows if not v[2]]),
        panels=[category([v for v in rows if v[0]==k]) for k in range(3)],
        tables={label:category([v for v in rows if v[1]==label]) for label in ('regular','muted')})


def report():
    start = process_time()
    meta = old.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),meta}
    files.update(Path(v.__file__) for v in (model,practice,practice.job,old.trial))
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    trials,train,_ = practice.load(files)
    motor = model.Practice(train['forecast'],train['award'])
    records = {}
    for sign in (1,2):
        path = old.ROOT/f'slot-{sign}.json'
        files.add(path)
        data = _read(path)
        for g,group in data['rows'].items():
            for i,row in enumerate(group):
                for order in old.ORDERS[:2]:
                    table = old.trial.surface(order,i,len(group))
                    s = row['streams'][order]['keep']
                    f = np.array(s['f'])
                    for role in ('learned','cold'):
                        pred = motor.predict(f,role)
                        for kind,a in [('original',0),('corrected',SHIFTS.index(-SHIFTS[sign]))]:
                            y = s['award'][a]
                            info = evidence(pred[a],sign,y)
                            records.setdefault(role+'_'+kind,[]).append((int(g),table,y,info))
    assert all(len(v)==160 for v in records.values())
    return dict(motor=paired(trials),odds={k:split(v) for k,v in records.items()},cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    report_data = report()
    _write(ROOT/'results.json',report_data)
    print(report_data['motor'],report_data['cpu'])
    for k,v in report_data['odds'].items():
        print(k,v['all'],[round(j['actual'],3) for j in v['panels']])
        print([v[q] for q in ('wins','faults')])
        print([round(j['actual'],3) for j in v['tables'].values()])
