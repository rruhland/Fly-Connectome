"""CL554. Compare forecasts committed on public histories before encounters."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import cause_grid as grid, impulse_pairs as fit, wrist_exchange_score as verify
from .cause_grid import job,study,mount,ROOT,prior
from .wrist_exchange_score import check

METHODS = ('zero','last','mean','survey')


def roll_increment(arm,q,angle):
    def normal(a):
        n = a.pose(q)[0,3:]
        return n*np.sign(n[2])
    return normal(mount.Survey(arm,angle))-normal(arm)


class Shadow:
    def __init__(self,delta,scale):
        self.last = np.zeros(3)
        self.drift = prior.Drift(0.)
        self.delta = delta
        self.scale = scale
        self.visible = np.zeros(3)

    def update(self,t,deadline,v,n):
        previous = self.drift.n
        self.drift.read(t,deadline,v,n)
        if self.drift.n!=previous:
            self.last = v-n*(v@n)
        self.visible = self.scale*max(0.,-n@v)*self.delta

    def snapshot(self):
        return np.stack((np.zeros(3),self.last,self.drift.bias,self.visible))[:,:2].copy()


def evaluate(d,score,scale):
    log = {}
    survey = d['survey']
    measured = survey['visible']
    def transform(role,build,*args):
        step = prior.transform(role,build,*args)
        p = step.__self__.player
        delta = roll_increment(p.arm,np.array(survey['q']),measured[0] if measured else 0.)
        observer = Shadow(delta,scale)
        update = p.update
        def observe(packet):
            update(packet)
            observer.update(p.tick,p.deadline,packet[2],p.axis)
        p.update = observe
        def capture(x,q):
            action = step(x,q)
            if p.tick%2:
                log[p.tick-1] = (observer.drift.n,observer.snapshot())
            return action
        return capture
    result = verify.reissue(d,score,'baseline',transform)
    events = d['record']['tape']['events']
    impacts = {e['index']:e['time'] for e in events if e['kind']=='contact'}
    flights = []
    for e in events:
        if e['kind']!='bounce':
            continue
        contact = impacts[e['index']]
        t = max(k for k in log if k/60<contact-1.e-10)
        count,y = log[t]
        v = np.array(e['velocity'][:2])
        error = np.linalg.norm(y-v,axis=1)
        flights.append(dict(index=e['index'],tick=t,writes=count,truth=v.tolist(),
                       forecasts=y.tolist(),errors=error.tolist()))
    return dict(survey=measured,credited=result['flights'],stop=result['stop'],
                ticks=result['ticks'],flights=flights)


def report():
    start = process_time()
    record = fit.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',record}
    files.update(Path(m.__file__) for m in (grid,job,prior,verify,mount,check,check.audit,verify.compare))
    scale = sum(json.loads(record.read_text())['coefs'][1])
    rows = []
    cpu = 0.
    for i in range(16):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        d,score = check.audit.load(path)
        rig,angle,c = grid.condition(i)
        assert d['rig']==rig and d['twist']==angle and [d['release'],d['condition']]==json.loads(json.dumps(c))
        assert d['role']=='baseline' and d['record']['stats']['ticks']<=grid.CAP
        cpu += d['cpu']
        rows.append(evaluate(d,score,scale))
    first = np.array([r['flights'][0]['truth'] for r in rows])
    effects = {}
    for bit,name in zip((8,4,2,1),('rig','roll','lag','friction')):
        delta = np.array([first[i+bit]-first[i] for i in range(16) if not i&bit])
        sizes = np.linalg.norm(delta,axis=1)
        effects[name] = dict(mean=float(sizes.mean()),maximum=float(sizes.max()),
                             unchanged=int((sizes==0).sum()),delta=delta.tolist())
    summary = []
    for selection in (rows[:8],rows[8:]):
        groups = [r['flights'][1:] for r in selection if len(r['flights'])>1]
        errors = np.mean([np.mean([f['errors'] for f in group],axis=0) for group in groups],axis=0)
        summary.append(dict(n=len(groups),later=sum(map(len,groups)),
            ready=sum(f['writes']>0 for group in groups for f in group),
            survey=[r['survey'][0] if r['survey'] else None for r in selection],
            first=np.mean([r['flights'][0]['errors'] for r in selection],axis=0).tolist(),
            errors=dict(zip(METHODS,errors.tolist()))))
    passed = {k:all(s['errors'][k]<=.9*s['errors']['zero'] and (
              k!='mean' or s['errors'][k]<s['errors']['last']) for s in summary) for k in ('mean','survey')}
    cpu += process_time()-start
    print(cpu,summary,passed)
    print({k:v['mean'] for k,v in effects.items()})
    result = dict(cpu=cpu,scale=scale,rows=rows,methods=METHODS,effects=effects,summary=summary,passed=passed,
             pins={str(p.resolve().relative_to(Path.cwd())):study.snapshot.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
