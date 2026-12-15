"""CL252. Historical first-shot interventions and chosen-only updates."""
from pathlib import Path
from time import process_time
import numpy as np
from . import serve_risk as policy,serve_transfer_score as transfer
from .serve_transfer_score import job,prior,_read,_write,digest

ROOT = Path('artifacts/cl252_opening_risk')
ROLES = ('stock','wide','substitute','eight','thirtytwo','nearest','packet','frozen','online','cold')


def feature(h,player):
    x = np.asarray(h['x'])
    return dict(packet=x,forecast=player.observer.predict(*job.motor.cam.features(x)),q=np.array(h['q']))


def load(files):
    data,_ = transfer.load(files)
    old,_,src = prior.load()
    files.update(src)
    player = job.motor.Motor(False)
    practice = []
    for n in np.flatnonzero(old['first']):
        g,p,s,i,q,k = old['index'][n]
        path = (prior.optical.old,prior.optical.new)[g].source(p,s,i)
        files.add(path)
        pt = _read(path)['points'][q]
        w = pt['windows'][k]
        j = next(j for j,v in enumerate(w['pre']) if job.cap.signal.eligible('original',v['x'],False))
        h = w['pre'][j]
        assert j>0 and pt['card']['id']==old['launch'][n] and not k
        assert pt['credit'][0]['legal']==old['outcome'][n,0,0]
        practice.append((int(old['launch'][n]),feature(h,player),bool(pt['credit'][0]['legal'])))
    test = []
    for i,p,w,lead in job.cap.entries(files):
        x = feature(w['pre'][-lead],player)
        np.testing.assert_array_equal(x['forecast'],data['early'][i])
        assert p['card']['id']==data['launch'][i]
        test.append((int(data['launch'][i]),x))
    assert len({r[0] for r in practice+test})==112
    return practice,test,data


def play(mode,practice,test,read):
    learner = policy.Risk(mode)
    count = dict(eight=8,thirtytwo=32,cold=0).get(mode,len(practice))
    sources = []
    for launch,h,won in practice[:count]:
        learner.add(learner.features(**h),won)
        sources.append(launch)
    rows = []
    for i,(launch,h) in enumerate(test):
        x = learner.features(**h)
        intervene,ids,votes = learner.decide(x)
        action = {'stock':0,'substitute':5,'wide':1}.get(mode,5 if intervene else 0)
        paid,stable = read(i,action)
        rows.append(dict(launch=launch,action=action,legal=paid,stable=stable,n=len(sources),
                         neighbors=[sources[j] for j in ids],faults=votes))
        if mode in ('online','cold') and action==0:
            learner.add(x,paid)
            sources.append(launch)
    return rows


def summarize(rows,base):
    y = np.array([r['legal'] for r in rows])
    launch = np.array([r['launch'] for r in rows])
    valid = np.array([r['legal'] for r in base])
    return dict(legal=int(y.sum()),stable=sum(r['stable'] for r in rows),first=int(y[:5].sum()),
                replaced=sum(r['action']==5 for r in rows),saved=launch[y&~valid].tolist(),
                lost=launch[valid&~y].tolist(),panels=y.reshape(2,16).sum(1).tolist())


def report():
    start = process_time()
    meta = transfer.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta}
    files.update(Path(m.__file__) for m in (policy,transfer,job,job.cap,job.motor,job.motor.cam,prior))
    orig = _read(meta)
    assert orig['opportunity'] and all(digest(k)==v for k,v in orig['pins'].items())
    practice,test,d = load(files)
    def read(i,a):
        y = d['outcome'][i,a]
        return bool(y[0]),bool(y.all())
    records = {k:play(k,practice,test,read) for k in ROLES}
    scores = {k:summarize(r,records['stock']) for k,r in records.items()}
    frozen = scores['frozen']
    advance = len(frozen['saved'])>=2 and not frozen['lost'] and frozen['stable']>=scores['stock']['stable']
    adapt = all(x>y for x,y in zip(scores['online']['panels'],frozen['panels'],strict=True))
    faults = {r['launch']:v['faults'] for r,v in zip(records['stock'],records['frozen'],strict=True) if not r['legal']}
    return dict(advance=advance,adapt=adapt,fault_votes=faults,scores=scores,records=records,
                cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['adapt'],r['fault_votes'],r['cpu'])
    for k,s in r['scores'].items():
        print(k,s['legal'],s['stable'],s['first'],s['replaced'],s['saved'],s['lost'],s['panels'])
